// metal/src/poly/basinkv.cpp - Native Apple Silicon Metal implementation of BasinKV sparse KV
// offload & lookahead prefetch for strata-poly (UMA zero-copy + non-UVA staged fallback,
// Quest INT8 & SphereIndex INT4 indices, INT8 & WHT-INT4 host KV, Metal-graph-capturable decode).
#include "basinkv.hpp"
#include "launch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

constexpr int32_t kMaxSparseSlots = 2048;
constexpr int32_t kMaxTransferCap = 64;
constexpr int32_t kPrefillTile    = 256;

struct BasinArgs {
    const void* p[20]{};
    int64_t i64[3]{};
    int32_t n[16]{};
    float   f[2]{};
};
static_assert(sizeof(BasinArgs) == 256);

// Packed 24-byte per-(seq, layer) device scalars (offsetof(eff_pos) == 8 for interior d_eff_pos_seq).
struct alignas(8) BasinDevScalars {
    int64_t   step           = 0;
    long long eff_pos        = 0;
    int32_t   seq_len        = 0;
    int32_t   flush_dst_phys = -1;
};
static_assert(sizeof(BasinDevScalars) == 24);
static_assert(offsetof(BasinDevScalars, step) == 0);
static_assert(offsetof(BasinDevScalars, eff_pos) == 8);
static_assert(offsetof(BasinDevScalars, seq_len) == 16);
static_assert(offsetof(BasinDevScalars, flush_dst_phys) == 20);

struct ResBuilder {
    const void* ptrs[24]{};
    gpu::metal::Access modes[24]{};
    size_t count = 0;

    void add(const void* p, gpu::metal::Access m) {
        if (!p) return;
        if (count >= 24) throw std::logic_error("BasinKV: ResBuilder overflow");
        ptrs[count] = p;
        modes[count] = m;
        ++count;
    }

    gpu::metal::Resources build() const noexcept {
        return {ptrs, count, true, nullptr, modes, nullptr};
    }
};

inline void bck(gpu::Error err, const char* what) {
    if (err == gpu::kSuccess) return;
    gpu::get_last_error();
    throw std::runtime_error(std::string("BasinKV: ") + what + ": " + gpu::error_string(err));
}

struct ScopedDevice {
    int prev = -1;
    bool switched = false;
    explicit ScopedDevice(int target) {
        if (target < 0) return;
        bck(gpu::get_device(&prev), "get_device");
        if (prev != target) {
            bck(gpu::set_device(target), "set_device");
            switched = true;
        }
    }
    ~ScopedDevice() {
        if (switched && prev >= 0) (void) gpu::set_device(prev);
    }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
};

inline gpu::Stream to_stream(void* s) noexcept { return static_cast<gpu::Stream>(s); }

inline uint32_t grid_div(int64_t n, uint32_t per) noexcept {
    return n > 0 ? static_cast<uint32_t>((n + static_cast<int64_t>(per) - 1) / static_cast<int64_t>(per)) : 0u;
}

inline int32_t canonical_ring_slot(int32_t blk, int32_t lstart, int32_t local_blocks) noexcept {
    const int32_t cap = local_blocks - 1;
    if (cap <= 0) return -1;
    int32_t off = (blk - lstart) % cap;
    if (off < 0) off += cap;
    return lstart + off;
}

const std::string& basinkv_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_BASINKV_SOURCE);
    return src;
}

void run_kernel(const char* name, const BasinArgs& a, gpu::Stream stream,
                gpu::metal::Grid groups, uint32_t threads, const ResBuilder& rb,
                size_t tg_bytes = 0) {
    if (!groups.x || !groups.y || !groups.z) return;
    if (tg_bytes > 0) tg_bytes = (tg_bytes + 15u) & ~size_t(15);
    metal_detail::dispatch("poly_basinkv", basinkv_source(), name, a, stream,
                           groups, threads, rb.build(), tg_bytes);
}

const char* pick_wht_kernel(int32_t D,
                            const char* k64, const char* k128, const char* k192,
                            const char* k256, const char* k320, const char* k512) {
    switch (D) {
        case 64:  return k64;
        case 128: return k128;
        case 192: return k192;
        case 256: return k256;
        case 320: return k320;
        case 512: return k512;
        default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim");
    }
}

void dispatch_set_scalars(BasinDevScalars* d_scalars, int32_t seq_val,
                          int64_t step_val, long long eff_val,
                          gpu::Stream stream) {
    BasinArgs a;
    a.p[0] = d_scalars;
    a.n[0] = seq_val;
    a.i64[0] = step_val;
    a.i64[1] = static_cast<int64_t>(eff_val);
    ResBuilder rb;
    rb.add(d_scalars, gpu::metal::Access::W);
    run_kernel("bkv_set_scalars", a, stream, {1, 1, 1}, 1, rb);
}

void dispatch_set_step(BasinDevScalars* d_scalars, int64_t step_val, gpu::Stream stream) {
    if (!d_scalars) return;
    BasinArgs a;
    a.p[0] = d_scalars;
    a.i64[0] = step_val;
    ResBuilder rb;
    rb.add(d_scalars, gpu::metal::Access::RW);
    run_kernel("bkv_set_step", a, stream, {1, 1, 1}, 1, rb);
}

void dispatch_alloc_phys_blk_if_boundary(int32_t* d_block_table, int32_t* d_free_stack,
                                         int32_t* d_free_top, int32_t* d_refcount,
                                         int32_t* d_pool_oom, BasinDevScalars* d_scalars,
                                         const long long* d_pos_ptr,
                                         int32_t M, int32_t B, int32_t max_seq_len,
                                         int32_t static_pos, int32_t P_cap,
                                         gpu::Stream stream) {
    BasinArgs a;
    a.p[0] = d_block_table;
    a.p[1] = d_free_stack;
    a.p[2] = d_free_top;
    a.p[3] = d_refcount;
    a.p[4] = d_pool_oom;
    a.p[5] = d_scalars;
    a.p[6] = d_pos_ptr;
    a.n[0] = M;
    a.n[1] = B;
    a.n[2] = max_seq_len;
    a.n[3] = static_pos;
    a.n[4] = P_cap;
    ResBuilder rb;
    rb.add(d_block_table, gpu::metal::Access::RW);
    rb.add(d_free_stack, gpu::metal::Access::RW);
    rb.add(d_free_top, gpu::metal::Access::RW);
    rb.add(d_refcount, gpu::metal::Access::RW);
    rb.add(d_pool_oom, gpu::metal::Access::RW);
    rb.add(d_scalars, gpu::metal::Access::RW);
    rb.add(d_pos_ptr, gpu::metal::Access::R);
    run_kernel("bkv_alloc_phys_blk_if_boundary", a, stream, {1, 1, 1}, 1, rb);
}

void dispatch_stage_q_inc_step(float* dst_q, const float* src_q, int32_t n_elems,
                               int64_t* d_step, gpu::Stream stream) {
    BasinArgs a;
    a.p[0] = dst_q;
    a.p[1] = src_q;
    a.p[2] = d_step;
    a.n[0] = n_elems;
    ResBuilder rb;
    rb.add(dst_q, gpu::metal::Access::W);
    rb.add(src_q, gpu::metal::Access::R);
    rb.add(d_step, gpu::metal::Access::RW);
    run_kernel("bkv_stage_q_inc_step", a, stream, {1, 1, 1}, 256, rb);
}

void dispatch_fill_i32(int32_t* dst, int64_t n, int32_t val, gpu::Stream stream) {
    if (n <= 0) return;
    BasinArgs a;
    a.p[0] = dst;
    a.i64[0] = n;
    a.n[0] = val;
    ResBuilder rb;
    rb.add(dst, gpu::metal::Access::W);
    run_kernel("bkv_fill_i32", a, stream, {grid_div(n, 256), 1, 1}, 256, rb);
}

void dispatch_copy_f32_to_f16_rows(const float* k_in, const float* v_in,
                                   uint16_t* hot_k, uint16_t* hot_v,
                                   int64_t in_row0, int64_t dst_row0,
                                   int32_t count, int32_t row_elems, gpu::Stream stream) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    if (total <= 0) return;
    BasinArgs a;
    a.p[0] = k_in;
    a.p[1] = v_in;
    a.p[2] = hot_k;
    a.p[3] = hot_v;
    a.i64[0] = in_row0;
    a.i64[1] = dst_row0;
    a.i64[2] = total;
    a.n[0] = row_elems;
    ResBuilder rb;
    rb.add(k_in, gpu::metal::Access::R);
    rb.add(v_in, gpu::metal::Access::R);
    rb.add(hot_k, gpu::metal::Access::W);
    rb.add(hot_v, gpu::metal::Access::W);
    run_kernel("bkv_copy_f32_to_f16_rows", a, stream, {grid_div(total, 256), 1, 1}, 256, rb);
}

void dispatch_copy_f32_to_q8_rows(const float* k_in, const float* v_in,
                                  int8_t* hot_k_q8, int8_t* hot_v_q8,
                                  uint16_t* hot_k_scale, uint16_t* hot_v_scale,
                                  int64_t in_row0, int64_t dst_row0,
                                  int32_t count, int32_t row_elems, gpu::Stream stream) {
    const int64_t total_groups = static_cast<int64_t>(count) * (row_elems >> 5);
    if (total_groups <= 0) return;
    BasinArgs a;
    a.p[0] = k_in;
    a.p[1] = v_in;
    a.p[2] = hot_k_q8;
    a.p[3] = hot_v_q8;
    a.p[4] = hot_k_scale;
    a.p[5] = hot_v_scale;
    a.i64[0] = in_row0;
    a.i64[1] = dst_row0;
    a.i64[2] = total_groups;
    a.n[0] = row_elems;
    ResBuilder rb;
    rb.add(k_in, gpu::metal::Access::R);
    rb.add(v_in, gpu::metal::Access::R);
    rb.add(hot_k_q8, gpu::metal::Access::W);
    rb.add(hot_v_q8, gpu::metal::Access::W);
    rb.add(hot_k_scale, gpu::metal::Access::W);
    rb.add(hot_v_scale, gpu::metal::Access::W);
    run_kernel("bkv_copy_f32_to_q8_rows", a, stream, {grid_div(total_groups, 8), 1, 1}, 256, rb);
}

void dispatch_copy_f16_to_q8_rows(const uint16_t* k_in, const uint16_t* v_in,
                                  int8_t* hot_k_q8, int8_t* hot_v_q8,
                                  uint16_t* hot_k_scale, uint16_t* hot_v_scale,
                                  int64_t in_row0, int64_t dst_row0,
                                  int32_t count, int32_t row_elems, gpu::Stream stream) {
    const int64_t total_groups = static_cast<int64_t>(count) * (row_elems >> 5);
    if (total_groups <= 0) return;
    BasinArgs a;
    a.p[0] = k_in;
    a.p[1] = v_in;
    a.p[2] = hot_k_q8;
    a.p[3] = hot_v_q8;
    a.p[4] = hot_k_scale;
    a.p[5] = hot_v_scale;
    a.i64[0] = in_row0;
    a.i64[1] = dst_row0;
    a.i64[2] = total_groups;
    a.n[0] = row_elems;
    ResBuilder rb;
    rb.add(k_in, gpu::metal::Access::R);
    rb.add(v_in, gpu::metal::Access::R);
    rb.add(hot_k_q8, gpu::metal::Access::W);
    rb.add(hot_v_q8, gpu::metal::Access::W);
    rb.add(hot_k_scale, gpu::metal::Access::W);
    rb.add(hot_v_scale, gpu::metal::Access::W);
    run_kernel("bkv_copy_f16_to_q8_rows", a, stream, {grid_div(total_groups, 8), 1, 1}, 256, rb);
}

void dispatch_dequant_q8_to_f16_rows(const int8_t* hot_k_q8, const int8_t* hot_v_q8,
                                     const uint16_t* hot_k_scale, const uint16_t* hot_v_scale,
                                     uint16_t* dst_k_f16, uint16_t* dst_v_f16,
                                     int64_t src_row0, int64_t dst_row0,
                                     int32_t count, int32_t row_elems, gpu::Stream stream) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    if (total <= 0) return;
    BasinArgs a;
    a.p[0] = hot_k_q8;
    a.p[1] = hot_v_q8;
    a.p[2] = hot_k_scale;
    a.p[3] = hot_v_scale;
    a.p[4] = dst_k_f16;
    a.p[5] = dst_v_f16;
    a.i64[0] = src_row0;
    a.i64[1] = dst_row0;
    a.i64[2] = total;
    a.n[0] = row_elems;
    ResBuilder rb;
    rb.add(hot_k_q8, gpu::metal::Access::R);
    rb.add(hot_v_q8, gpu::metal::Access::R);
    rb.add(hot_k_scale, gpu::metal::Access::R);
    rb.add(hot_v_scale, gpu::metal::Access::R);
    rb.add(dst_k_f16, gpu::metal::Access::W);
    rb.add(dst_v_f16, gpu::metal::Access::W);
    run_kernel("bkv_dequant_q8_to_f16_rows", a, stream, {grid_div(total, 256), 1, 1}, 256, rb);
}

void dispatch_recompute_tail_extrema(const uint16_t* hot_k, float* tail_k_min, float* tail_k_max,
                                     int32_t H_kv, int32_t B, int32_t D, int32_t slot, int32_t valid_toks,
                                     gpu::Stream stream) {
    const int64_t total = static_cast<int64_t>(H_kv) * D;
    if (total <= 0) return;
    BasinArgs a;
    a.p[0] = hot_k;
    a.p[1] = tail_k_min;
    a.p[2] = tail_k_max;
    a.n[0] = H_kv;
    a.n[1] = B;
    a.n[2] = D;
    a.n[3] = slot;
    a.n[4] = valid_toks;
    ResBuilder rb;
    rb.add(hot_k, gpu::metal::Access::R);
    rb.add(tail_k_min, gpu::metal::Access::W);
    rb.add(tail_k_max, gpu::metal::Access::W);
    run_kernel("bkv_recompute_tail_extrema", a, stream, {grid_div(total, 256), 1, 1}, 256, rb);
}

void dispatch_recompute_tail_extrema_q8(const int8_t* hot_k_q8, const uint16_t* hot_k_scale,
                                        float* tail_k_min, float* tail_k_max,
                                        int32_t H_kv, int32_t B, int32_t D, int32_t slot, int32_t valid_toks,
                                        gpu::Stream stream) {
    const int64_t total = static_cast<int64_t>(H_kv) * D;
    if (total <= 0) return;
    BasinArgs a;
    a.p[0] = hot_k_q8;
    a.p[1] = hot_k_scale;
    a.p[2] = tail_k_min;
    a.p[3] = tail_k_max;
    a.n[0] = H_kv;
    a.n[1] = B;
    a.n[2] = D;
    a.n[3] = slot;
    a.n[4] = valid_toks;
    ResBuilder rb;
    rb.add(hot_k_q8, gpu::metal::Access::R);
    rb.add(hot_k_scale, gpu::metal::Access::R);
    rb.add(tail_k_min, gpu::metal::Access::W);
    rb.add(tail_k_max, gpu::metal::Access::W);
    run_kernel("bkv_recompute_tail_extrema_q8", a, stream, {grid_div(total, 256), 1, 1}, 256, rb);
}

void dispatch_zero_f16_rows(uint16_t* hot_k, uint16_t* hot_v,
                            int64_t dst_row0, int32_t count, int32_t row_elems, gpu::Stream stream) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    if (total <= 0) return;
    BasinArgs a;
    a.p[0] = hot_k;
    a.p[1] = hot_v;
    a.i64[0] = dst_row0;
    a.i64[1] = total;
    a.n[0] = row_elems;
    ResBuilder rb;
    rb.add(hot_k, gpu::metal::Access::W);
    rb.add(hot_v, gpu::metal::Access::W);
    run_kernel("bkv_zero_f16_rows", a, stream, {grid_div(total, 256), 1, 1}, 256, rb);
}

void dispatch_zero_q8_rows(int8_t* hot_k_q8, int8_t* hot_v_q8,
                           uint16_t* hot_k_scale, uint16_t* hot_v_scale,
                           int64_t dst_row0, int32_t count, int32_t row_elems, gpu::Stream stream) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    if (total <= 0) return;
    BasinArgs a;
    a.p[0] = hot_k_q8;
    a.p[1] = hot_v_q8;
    a.p[2] = hot_k_scale;
    a.p[3] = hot_v_scale;
    a.i64[0] = dst_row0;
    a.i64[1] = total;
    a.n[0] = row_elems;
    ResBuilder rb;
    rb.add(hot_k_q8, gpu::metal::Access::W);
    rb.add(hot_v_q8, gpu::metal::Access::W);
    rb.add(hot_k_scale, gpu::metal::Access::W);
    rb.add(hot_v_scale, gpu::metal::Access::W);
    run_kernel("bkv_zero_q8_rows", a, stream, {grid_div(total, 256), 1, 1}, 256, rb);
}

void dispatch_f16_to_f32(const uint16_t* src, float* dst, int64_t n, gpu::Stream stream) {
    if (n <= 0) return;
    BasinArgs a;
    a.p[0] = src;
    a.p[1] = dst;
    a.i64[0] = n;
    ResBuilder rb;
    rb.add(src, gpu::metal::Access::R);
    rb.add(dst, gpu::metal::Access::W);
    run_kernel("bkv_f16_to_f32", a, stream, {grid_div(n, 256), 1, 1}, 256, rb);
}

struct LayerState {
    // Fixed GPU hot slab: either FP16 NHD [W * B, H_kv, D] OR opt-in Q8_0 (codes + FP16 scales)
    uint16_t* hot_k       = nullptr;
    uint16_t* hot_v       = nullptr;
    int8_t*   hot_k_q8    = nullptr;
    int8_t*   hot_v_q8    = nullptr;
    uint16_t* hot_k_scale = nullptr;
    uint16_t* hot_v_scale = nullptr;

    // Shared host KV tier + UMA GPU device pointers
    int8_t* host_k_i8     = nullptr;
    int8_t* host_v_i8     = nullptr;
    float*  host_k_scale  = nullptr;
    float*  host_v_scale  = nullptr;
    int8_t* dev_host_k_i8 = nullptr;
    int8_t* dev_host_v_i8 = nullptr;
    float*  dev_host_sk   = nullptr;
    float*  dev_host_sv   = nullptr;

    // GPU Quest INT8 index
    int8_t* idx_k_min  = nullptr;
    int8_t* idx_k_max  = nullptr;
    float*  idx_smin   = nullptr;
    float*  idx_smax   = nullptr;
    float*  tail_k_min = nullptr;
    float*  tail_k_max = nullptr;

    // GPU SphereIndex INT4
    uint8_t*  sphere_packed = nullptr;
    float*    sphere_scale  = nullptr;
    uint16_t* sphere_radii  = nullptr;

    // Packed 24-byte device scalars for Metal-graph-safe decode (+ UMA host view)
    BasinDevScalars* d_scalars = nullptr;
    BasinDevScalars* h_scalars = nullptr;

    // Paged cold-pool logical-to-physical block table [M] (nullptr in legacy static mode)
    int32_t* d_block_table = nullptr;
    int32_t* h_block_table = nullptr;

    int32_t*   d_seq_len_ptr() const noexcept { return d_scalars ? &d_scalars->seq_len : nullptr; }
    int64_t*   d_step_ptr()    const noexcept { return d_scalars ? &d_scalars->step : nullptr; }
    long long* d_eff_pos_ptr() const noexcept { return d_scalars ? &d_scalars->eff_pos : nullptr; }

    // Page tables & transfer plan
    int32_t*  gpu_to_cpu         = nullptr; // [H_kv, W]
    int32_t*  cpu_to_gpu         = nullptr; // [H_kv, M]
    int64_t*  last_selected_step = nullptr; // [H_kv, W]
    int32_t*  src_cpu_blocks     = nullptr; // [H_kv, plan_cap]
    int32_t*  dst_gpu_slots      = nullptr; // [H_kv, plan_cap]
    uint8_t*  admit_valid        = nullptr; // [H_kv, plan_cap]
    uint64_t* admitted_counter   = nullptr; // [1]
    float*    q_staging          = nullptr; // [H_q, D]
    float*    ext_scores         = nullptr; // [H_kv, M] per-(seq, layer) external scores (--basinkv-qsa)

    int32_t seq_len            = 0;
    int32_t flushed_blks       = 0;
    int32_t host_valid_rows    = 0;
    int64_t step               = 0;
    bool    device_state_dirty = false;
};

struct BasinPrefixSnapshot {
    uint64_t id          = 0;
    uint64_t lru_tick    = 0;
    int32_t  prefix_len  = 0;
    std::vector<int32_t> layer_len;                  // [L]
    std::vector<std::vector<int32_t>> phys_blocks;   // [L][full_blks]
    // Compact cached GPU index for [0..full_blks-1] per layer (zero index rebuild on mount)
    std::vector<std::vector<uint8_t>>  sp_packed;
    std::vector<std::vector<float>>    sp_scale;
    std::vector<std::vector<uint16_t>> sp_radii;
    std::vector<std::vector<int8_t>>   q_kmin;
    std::vector<std::vector<int8_t>>   q_kmax;
    std::vector<std::vector<float>>    q_smin;
    std::vector<std::vector<float>>    q_smax;
    // <= B - 1 open tail FP16 rows per layer
    std::vector<std::vector<uint16_t>> open_tail_k;
    std::vector<std::vector<uint16_t>> open_tail_v;
    size_t index_bytes = 0;
};

}  // namespace

struct BasinKvPool::Impl {
    BasinKvConfig cfg{};
    bool initialized = false;
    bool use_uva     = false;
    bool is_paged    = false;
    int32_t pool_cap = 0;

    // Paged shared physical cold-block pool: Block-Major [P_cap, H_kv, B, hd] / [P_cap, H_kv, B]
    int8_t* pool_host_k_i8    = nullptr;
    int8_t* pool_host_v_i8    = nullptr;
    float*  pool_host_k_scale = nullptr;
    float*  pool_host_v_scale = nullptr;
    int8_t* pool_dev_k_i8     = nullptr;
    int8_t* pool_dev_v_i8     = nullptr;
    float*  pool_dev_sk       = nullptr;
    float*  pool_dev_sv       = nullptr;

    // Device-authoritative allocator metadata (+ UMA host views)
    int32_t* d_free_stack = nullptr;
    int32_t* h_free_stack = nullptr;
    int32_t* d_free_top   = nullptr;
    int32_t* h_free_top   = nullptr;
    int32_t* d_refcount   = nullptr;
    int32_t* h_refcount   = nullptr;
    int32_t* d_pool_oom   = nullptr;
    int32_t* h_pool_oom   = nullptr;

    bool    pool_gpu_dirty     = false;
    int32_t approx_free_blocks = 0;

    // Direct CoW shared-prefix snapshots (LRU managed)
    std::unordered_map<uint64_t, BasinPrefixSnapshot> prefix_snapshots;
    uint64_t next_prefix_id   = 0;
    uint64_t prefix_lru_clock = 0;

    std::vector<float> h_wht_signs;
    float* d_wht_signs   = nullptr; // [D]
    float* shared_scores = nullptr; // [H_kv, M]

    // Non-UVA staging buffers (only allocated when !use_uva)
    int8_t*  stage_k_dev  = nullptr;
    int8_t*  stage_v_dev  = nullptr;
    float*   stage_sk_dev = nullptr;
    float*   stage_sv_dev = nullptr;
    int32_t* stage_h_dev  = nullptr;
    int32_t* stage_s_dev  = nullptr;
    int32_t  stage_cap_blks = 0;

    std::vector<LayerState> layers; // flat [seq * n_layers + layer]

    // ---- Cold-tier addressing helpers (static vs paged) ----
    int8_t* cold_host_k(const LayerState& st) const noexcept { return is_paged ? pool_host_k_i8 : st.host_k_i8; }
    int8_t* cold_host_v(const LayerState& st) const noexcept { return is_paged ? pool_host_v_i8 : st.host_v_i8; }
    float*  cold_host_sk(const LayerState& st) const noexcept { return is_paged ? pool_host_k_scale : st.host_k_scale; }
    float*  cold_host_sv(const LayerState& st) const noexcept { return is_paged ? pool_host_v_scale : st.host_v_scale; }
    int8_t* cold_dev_k(const LayerState& st) const noexcept { return is_paged ? pool_dev_k_i8 : st.dev_host_k_i8; }
    int8_t* cold_dev_v(const LayerState& st) const noexcept { return is_paged ? pool_dev_v_i8 : st.dev_host_v_i8; }
    float*  cold_dev_sk(const LayerState& st) const noexcept { return is_paged ? pool_dev_sk : st.dev_host_sk; }
    float*  cold_dev_sv(const LayerState& st) const noexcept { return is_paged ? pool_dev_sv : st.dev_host_sv; }

    bool host_block_index(const LayerState& st, int32_t h, int32_t blk, size_t& out_idx) const noexcept {
        if (is_paged) {
            if (!st.h_block_table || blk < 0 || blk >= cfg.max_blocks()) return false;
            const int32_t phys = st.h_block_table[blk];
            if (phys < 0 || phys >= pool_cap) return false;
            out_idx = static_cast<size_t>(phys) * static_cast<size_t>(cfg.n_head_kv) + static_cast<size_t>(h);
            return true;
        }
        out_idx = static_cast<size_t>(h) * static_cast<size_t>(cfg.max_blocks()) + static_cast<size_t>(blk);
        return true;
    }

    // ---- Two-phase RAII physical block lease & CoW helpers ----
    struct PhysBlockLease {
        Impl* impl = nullptr;
        std::vector<int32_t> blocks;
        bool committed = false;

        PhysBlockLease() = default;
        explicit PhysBlockLease(Impl* im) : impl(im) {}
        PhysBlockLease(PhysBlockLease&& o) noexcept
            : impl(o.impl), blocks(std::move(o.blocks)), committed(o.committed) {
            o.impl = nullptr;
            o.committed = true;
        }
        PhysBlockLease& operator=(PhysBlockLease&&) = delete;
        PhysBlockLease(const PhysBlockLease&) = delete;
        PhysBlockLease& operator=(const PhysBlockLease&) = delete;

        ~PhysBlockLease() {
            if (!committed && impl && !blocks.empty()) {
                impl->release_fresh_blocks_no_throw(blocks);
            }
        }
    };

    void release_fresh_blocks_no_throw(const std::vector<int32_t>& blks) noexcept {
        if (!is_paged || !h_free_top || !h_free_stack || !h_refcount) return;
        for (int32_t phys : blks) {
            if (phys < 0 || phys >= pool_cap) continue;
            h_refcount[phys] = 0;
            h_free_stack[(*h_free_top)++] = phys;
        }
        approx_free_blocks = *h_free_top;
    }

    void decref_phys_block_synced(int32_t phys) {
        if (phys < 0 || phys >= pool_cap) return;
        const int32_t rc = h_refcount[phys];
        if (rc <= 0)
            throw std::logic_error("BasinKV: physical block refcount underflow (phys=" + std::to_string(phys) + ")");
        h_refcount[phys] = rc - 1;
        if (rc == 1) {
            if (*h_free_top >= pool_cap)
                throw std::logic_error("BasinKV: free_stack overflow on release");
            h_free_stack[(*h_free_top)++] = phys;
        }
        approx_free_blocks = *h_free_top;
    }

    void incref_phys_block_synced(int32_t phys) {
        if (phys < 0 || phys >= pool_cap)
            throw std::out_of_range("BasinKV: incref invalid physical block");
        if (h_refcount[phys] <= 0)
            throw std::logic_error("BasinKV: incref on unreferenced physical block");
        ++h_refcount[phys];
    }

    void sync_pool_if_dirty(gpu::Stream stream, bool throw_on_oom = true) {
        if (!is_paged) return;
        if (pool_gpu_dirty) {
            if (stream) bck(gpu::stream_synchronize(stream), "sync_pool_if_dirty(stream)");
            else        bck(gpu::device_synchronize(), "sync_pool_if_dirty(device)");
            pool_gpu_dirty = false;
            approx_free_blocks = *h_free_top;
        }
        if (throw_on_oom && h_pool_oom && *h_pool_oom != 0) {
            *h_pool_oom = 0;
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted during GPU decode");
        }
    }

    bool evict_lru_prefix_cow_synced() {
        if (!is_paged || prefix_snapshots.empty()) return false;
        auto victim = prefix_snapshots.begin();
        for (auto it = std::next(victim); it != prefix_snapshots.end(); ++it) {
            if (it->second.lru_tick < victim->second.lru_tick) victim = it;
        }
        for (const auto& layer_blks : victim->second.phys_blocks) {
            for (int32_t phys : layer_blks) {
                if (phys >= 0) decref_phys_block_synced(phys);
            }
        }
        prefix_snapshots.erase(victim);
        return true;
    }

    PhysBlockLease acquire_blocks_lease(int32_t count, gpu::Stream stream) {
        PhysBlockLease lease(this);
        if (!is_paged || count <= 0) {
            lease.committed = true;
            return lease;
        }
        sync_pool_if_dirty(stream, /*throw_on_oom=*/true);
        while (*h_free_top < count) {
            if (!evict_lru_prefix_cow_synced()) {
                throw BasinKvPoolExhausted(
                    "BasinKV paged cold pool exhausted: need " + std::to_string(count) +
                    " blocks, free=" + std::to_string(*h_free_top) +
                    ", cap=" + std::to_string(pool_cap));
            }
        }
        lease.blocks.reserve(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            const int32_t phys = h_free_stack[--(*h_free_top)];
            h_refcount[phys] = 1;
            lease.blocks.push_back(phys);
        }
        approx_free_blocks = *h_free_top;
        return lease;
    }

    void copy_phys_block_prefix_rows(int32_t src_phys, int32_t dst_phys, int32_t n_rows) {
        if (n_rows <= 0 || src_phys < 0 || dst_phys < 0 || src_phys == dst_phys) return;
        const int32_t H = cfg.n_head_kv;
        const int32_t B = cfg.block_size;
        const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
        const size_t  copy_kv_bytes = static_cast<size_t>(n_rows) * hd;
        const size_t  copy_sc_bytes = static_cast<size_t>(n_rows) * sizeof(float);
        for (int32_t h = 0; h < H; ++h) {
            const size_t sidx = static_cast<size_t>(src_phys) * static_cast<size_t>(H) + static_cast<size_t>(h);
            const size_t didx = static_cast<size_t>(dst_phys) * static_cast<size_t>(H) + static_cast<size_t>(h);
            const size_t soff = sidx * static_cast<size_t>(B);
            const size_t doff = didx * static_cast<size_t>(B);
            std::memcpy(pool_host_k_i8 + doff * hd, pool_host_k_i8 + soff * hd, copy_kv_bytes);
            std::memcpy(pool_host_v_i8 + doff * hd, pool_host_v_i8 + soff * hd, copy_kv_bytes);
            std::memcpy(pool_host_k_scale + doff, pool_host_k_scale + soff, copy_sc_bytes);
            std::memcpy(pool_host_v_scale + doff, pool_host_v_scale + soff, copy_sc_bytes);
        }
    }

    // Ensure logical `blk` of `st` maps to an exclusively owned (refcount == 1) physical block.
    // Preserves `[0..preserve_rows)` rows from an existing shared block when CoW faulting mid-block.
    int32_t cow_prepare_write_block(LayerState& st, int32_t blk, int32_t preserve_rows, gpu::Stream stream) {
        if (!is_paged) return blk;
        sync_pool_if_dirty(stream, /*throw_on_oom=*/true);
        const int32_t old_phys = st.h_block_table[blk];
        if (old_phys >= 0 && old_phys < pool_cap && h_refcount[old_phys] == 1) {
            return old_phys;
        }
        PhysBlockLease lease = acquire_blocks_lease(1, stream);
        const int32_t new_phys = lease.blocks[0];
        if (old_phys >= 0 && old_phys < pool_cap && preserve_rows > 0) {
            copy_phys_block_prefix_rows(old_phys, new_phys, preserve_rows);
        }
        st.h_block_table[blk] = new_phys;
        lease.committed = true;
        if (old_phys >= 0 && old_phys < pool_cap) {
            decref_phys_block_synced(old_phys);
        }
        return new_phys;
    }

    // Release all physical blocks in `st.h_block_table[first_blk .. end_blk)` after ensuring GPU is done reading.
    void release_block_table_range(LayerState& st, int32_t first_blk, int32_t end_blk,
                                   gpu::Stream stream, bool already_synced = false) {
        if (!is_paged || !st.h_block_table) return;
        const int32_t M = cfg.max_blocks();
        first_blk = std::max<int32_t>(0, first_blk);
        end_blk   = std::min<int32_t>(M, end_blk);
        if (first_blk >= end_blk) return;

        sync_pool_if_dirty(stream, /*throw_on_oom=*/false);
        bool any_live = false;
        for (int32_t b = first_blk; b < end_blk; ++b) {
            if (st.h_block_table[b] >= 0) {
                any_live = true;
                break;
            }
        }
        if (!any_live) return;
        if (!already_synced) {
            if (stream) bck(gpu::stream_synchronize(stream), "release_block_table_range(stream)");
            else        bck(gpu::device_synchronize(), "release_block_table_range(device)");
        }
        for (int32_t b = first_blk; b < end_blk; ++b) {
            const int32_t phys = st.h_block_table[b];
            if (phys >= 0) {
                st.h_block_table[b] = -1;
                decref_phys_block_synced(phys);
            }
        }
    }

    int32_t slot_index(int32_t seq, int32_t layer) const {
        if (!initialized) throw std::logic_error("BasinKV: pool not initialized");
        if (seq < 0 || seq >= cfg.n_seqs) throw std::out_of_range("BasinKV: sequence index out of range");
        if (layer < 0 || layer >= cfg.n_layers) throw std::out_of_range("BasinKV: layer index out of range");
        return seq * cfg.n_layers + layer;
    }

    void validate_seq(int32_t seq) const {
        if (!initialized) throw std::logic_error("BasinKV: pool not initialized");
        if (seq < 0 || seq >= cfg.n_seqs) throw std::out_of_range("BasinKV: sequence index out of range");
    }

    void sync_slot_scalars_after_sync(LayerState& st) {
        st.seq_len = st.h_scalars->seq_len;
        st.step    = st.h_scalars->step;
        if (st.seq_len <= 0) {
            st.flushed_blks = 0;
        } else {
            const int32_t lazy_flushed = (st.seq_len - 1) / cfg.block_size;
            st.flushed_blks = std::min(st.seq_len / cfg.block_size, std::max(st.flushed_blks, lazy_flushed));
        }
        st.host_valid_rows = st.flushed_blks * cfg.block_size;
        st.device_state_dirty = false;
    }

    void sync_seqs_if_dirty(const int32_t* seqs, int32_t count, gpu::Stream stream) {
        if (!seqs || count <= 0) return;
        bool any_dirty = false;
        for (int32_t i = 0; i < count && !any_dirty; ++i) {
            const int32_t seq = seqs[i];
            if (seq < 0 || seq >= cfg.n_seqs) continue;
            const size_t base = static_cast<size_t>(seq) * static_cast<size_t>(cfg.n_layers);
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                if (layers[base + static_cast<size_t>(l)].device_state_dirty) {
                    any_dirty = true;
                    break;
                }
            }
        }
        if (!any_dirty) return;
        if (stream) bck(gpu::stream_synchronize(stream), "sync_seqs_if_dirty(stream)");
        else        bck(gpu::device_synchronize(), "sync_seqs_if_dirty(device)");
        if (is_paged) {
            pool_gpu_dirty = false;
            approx_free_blocks = *h_free_top;
        }
        for (int32_t i = 0; i < count; ++i) {
            const int32_t seq = seqs[i];
            if (seq < 0 || seq >= cfg.n_seqs) continue;
            const size_t base = static_cast<size_t>(seq) * static_cast<size_t>(cfg.n_layers);
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                LayerState& st = layers[base + static_cast<size_t>(l)];
                if (st.device_state_dirty) sync_slot_scalars_after_sync(st);
            }
        }
        if (is_paged && h_pool_oom && *h_pool_oom != 0) {
            *h_pool_oom = 0;
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted during GPU decode");
        }
    }

    void sync_all_if_dirty(gpu::Stream stream) {
        bool any_dirty = false;
        for (const auto& st : layers) {
            if (st.device_state_dirty) {
                any_dirty = true;
                break;
            }
        }
        if (!any_dirty) {
            if (is_paged) sync_pool_if_dirty(stream, /*throw_on_oom=*/true);
            return;
        }
        if (stream) bck(gpu::stream_synchronize(stream), "sync_all_if_dirty(stream)");
        else        bck(gpu::device_synchronize(), "sync_all_if_dirty(device)");
        if (is_paged) {
            pool_gpu_dirty = false;
            approx_free_blocks = *h_free_top;
        }
        for (auto& st : layers) {
            if (st.device_state_dirty) sync_slot_scalars_after_sync(st);
        }
        if (is_paged && h_pool_oom && *h_pool_oom != 0) {
            *h_pool_oom = 0;
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted during GPU decode");
        }
    }

    void sync_layer_if_dirty(int32_t slot, gpu::Stream stream) {
        if (!layers[static_cast<size_t>(slot)].device_state_dirty) return;
        const int32_t seq = slot / cfg.n_layers;
        sync_seqs_if_dirty(&seq, 1, stream);
    }

    void ensure_completed_tail_flushed(LayerState& st, gpu::Stream stream) {
        const int32_t B = cfg.block_size;
        const int32_t W = cfg.resident_blocks();
        if (st.seq_len <= 0 || (st.seq_len % B) != 0) return;
        const int32_t full_blks = st.seq_len / B;
        if (st.flushed_blks >= full_blks) return;
        const int32_t blk = full_blks - 1;
        const int32_t slot = (st.seq_len <= W * B) ? blk : cfg.tail_slot();
        launch_seal_hot_slot(st, slot, blk, stream);
        st.flushed_blks = full_blks;
        st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
    }

    void launch_topk_evict_rebind(LayerState& st, const float* scores_dev,
                                  int32_t elig_start, int32_t elig_end,
                                  const int32_t* d_seq_len_ptr, const int64_t* d_step_ptr,
                                  int32_t eff_cap, int64_t step, gpu::Stream stream) {
        BasinArgs a;
        a.p[0] = scores_dev;
        a.p[1] = st.gpu_to_cpu;
        a.p[2] = st.cpu_to_gpu;
        a.p[3] = st.last_selected_step;
        a.p[4] = st.src_cpu_blocks;
        a.p[5] = st.dst_gpu_slots;
        a.p[6] = st.admit_valid;
        a.p[7] = st.admitted_counter;
        a.p[8] = d_seq_len_ptr;
        a.p[9] = d_step_ptr;
        a.n[0] = cfg.n_head_kv;
        a.n[1] = cfg.max_blocks();
        a.n[2] = cfg.resident_blocks();
        a.n[3] = cfg.block_size;
        a.n[4] = cfg.local_blocks;
        a.n[5] = cfg.sink_blocks;
        a.n[6] = cfg.local_slot_start();
        a.n[7] = elig_start;
        a.n[8] = elig_end;
        a.n[9] = eff_cap;
        a.n[10] = cfg.successor_cofetch ? 1 : 0;
        a.i64[0] = step;

        ResBuilder rb;
        rb.add(scores_dev, gpu::metal::Access::R);
        rb.add(st.gpu_to_cpu, gpu::metal::Access::RW);
        rb.add(st.cpu_to_gpu, gpu::metal::Access::RW);
        rb.add(st.last_selected_step, gpu::metal::Access::RW);
        rb.add(st.src_cpu_blocks, gpu::metal::Access::W);
        rb.add(st.dst_gpu_slots, gpu::metal::Access::W);
        rb.add(st.admit_valid, gpu::metal::Access::W);
        rb.add(st.admitted_counter, gpu::metal::Access::RW);
        rb.add(d_seq_len_ptr, gpu::metal::Access::R);
        rb.add(d_step_ptr, gpu::metal::Access::R);
        run_kernel("bkv_topk_evict_rebind", a, stream, {static_cast<uint32_t>(cfg.n_head_kv), 1, 1}, 256, rb);
    }

    void launch_flush_rotate_seal(LayerState& st, int32_t cpu_M, int32_t cpu_dst_blk,
                                  int8_t* ck, int8_t* cv, float* csk, float* csv,
                                  int32_t static_pos, int64_t step,
                                  const long long* d_pos_ptr, bool use_dev_scalars,
                                  bool is_paged_bm, gpu::Stream stream) {
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const bool is_q8_hot = cfg.hot_is_q8();
        const BasinDevScalars* d_sc = (use_dev_scalars || (is_paged_bm && cpu_dst_blk < 0)) ? st.d_scalars : nullptr;
        BasinArgs a;
        a.p[0] = is_q8_hot ? static_cast<const void*>(st.hot_k_q8) : static_cast<const void*>(st.hot_k);
        a.p[1] = is_q8_hot ? static_cast<const void*>(st.hot_v_q8) : static_cast<const void*>(st.hot_v);
        a.p[2] = ck;
        a.p[3] = cv;
        a.p[4] = csk;
        a.p[5] = csv;
        a.p[6] = st.gpu_to_cpu;
        a.p[7] = st.cpu_to_gpu;
        a.p[8] = st.last_selected_step;
        if (is_sphere) {
            a.p[9]  = st.sphere_packed;
            a.p[10] = st.sphere_scale;
            a.p[11] = st.sphere_radii;
        } else {
            a.p[9]  = st.tail_k_min;
            a.p[10] = st.tail_k_max;
            a.p[11] = st.idx_k_min;
            a.p[12] = st.idx_k_max;
            a.p[13] = st.idx_smin;
            a.p[14] = st.idx_smax;
        }
        a.p[15] = d_wht_signs;
        a.p[16] = d_pos_ptr;
        a.p[17] = d_sc;
        a.p[18] = is_q8_hot ? st.hot_k_scale : nullptr;
        a.p[19] = is_q8_hot ? st.hot_v_scale : nullptr;
        a.n[0]  = cfg.n_head_kv;
        a.n[1]  = cfg.resident_blocks();
        a.n[2]  = cfg.max_blocks();
        a.n[3]  = cfg.block_size;
        a.n[4]  = cfg.head_dim;
        a.n[5]  = cfg.effective_rope_dim();
        a.n[6]  = cfg.max_seq_len;
        a.n[7]  = cfg.local_blocks;
        a.n[8]  = cfg.local_slot_start();
        a.n[9]  = cpu_M;
        a.n[10] = cpu_dst_blk;
        a.n[11] = static_pos;
        a.n[12] = is_sphere ? 1 : 0;
        a.n[13] = is_wht4 ? 1 : 0;
        a.n[14] = (use_dev_scalars ? 1 : 0) | (is_paged_bm ? 2 : 0);
        a.i64[0] = step;

        ResBuilder rb;
        if (is_q8_hot) {
            rb.add(st.hot_k_q8, gpu::metal::Access::RW);
            rb.add(st.hot_v_q8, gpu::metal::Access::RW);
            rb.add(st.hot_k_scale, gpu::metal::Access::RW);
            rb.add(st.hot_v_scale, gpu::metal::Access::RW);
        } else {
            rb.add(st.hot_k, gpu::metal::Access::RW);
            rb.add(st.hot_v, gpu::metal::Access::RW);
        }
        rb.add(ck, gpu::metal::Access::W);
        rb.add(cv, gpu::metal::Access::W);
        rb.add(csk, gpu::metal::Access::W);
        rb.add(csv, gpu::metal::Access::W);
        rb.add(st.gpu_to_cpu, gpu::metal::Access::RW);
        rb.add(st.cpu_to_gpu, gpu::metal::Access::RW);
        rb.add(st.last_selected_step, gpu::metal::Access::RW);
        if (is_sphere) {
            rb.add(st.sphere_packed, gpu::metal::Access::W);
            rb.add(st.sphere_scale, gpu::metal::Access::W);
            rb.add(st.sphere_radii, gpu::metal::Access::W);
        } else {
            rb.add(st.tail_k_min, gpu::metal::Access::R);
            rb.add(st.tail_k_max, gpu::metal::Access::R);
            rb.add(st.idx_k_min, gpu::metal::Access::W);
            rb.add(st.idx_k_max, gpu::metal::Access::W);
            rb.add(st.idx_smin, gpu::metal::Access::W);
            rb.add(st.idx_smax, gpu::metal::Access::W);
        }
        rb.add(d_wht_signs, gpu::metal::Access::R);
        rb.add(d_pos_ptr, gpu::metal::Access::R);
        rb.add(d_sc, gpu::metal::Access::R);

        const char* kname = nullptr;
        if (is_q8_hot) {
            kname = (!is_sphere && !is_wht4)
                ? "bkv_flush_rotate_seal_quest_i8_q8"
                : pick_wht_kernel(cfg.head_dim,
                                  "bkv_flush_rotate_seal_wht_q8_64", "bkv_flush_rotate_seal_wht_q8_128",
                                  "bkv_flush_rotate_seal_wht_q8_192", "bkv_flush_rotate_seal_wht_q8_256",
                                  "bkv_flush_rotate_seal_wht_q8_320", "bkv_flush_rotate_seal_wht_q8_512");
        } else {
            kname = (!is_sphere && !is_wht4)
                ? "bkv_flush_rotate_seal_quest_i8"
                : pick_wht_kernel(cfg.head_dim,
                                  "bkv_flush_rotate_seal_wht_64", "bkv_flush_rotate_seal_wht_128",
                                  "bkv_flush_rotate_seal_wht_192", "bkv_flush_rotate_seal_wht_256",
                                  "bkv_flush_rotate_seal_wht_320", "bkv_flush_rotate_seal_wht_512");
        }
        run_kernel(kname, a, stream, {static_cast<uint32_t>(cfg.n_head_kv), 1, 1}, 256, rb);
    }

    void launch_append_decode(LayerState& st, const float* k_f32, const float* v_f32,
                              const long long* d_pos_ptr, const int64_t* d_step_ptr,
                              int32_t static_pos, int64_t static_step, gpu::Stream stream) {
        const bool is_q8_hot = cfg.hot_is_q8();
        BasinArgs a;
        a.p[0]  = is_q8_hot ? static_cast<const void*>(st.hot_k_q8) : static_cast<const void*>(st.hot_k);
        a.p[1]  = is_q8_hot ? static_cast<const void*>(st.hot_v_q8) : static_cast<const void*>(st.hot_v);
        a.p[2]  = st.tail_k_min;
        a.p[3]  = st.tail_k_max;
        a.p[4]  = st.gpu_to_cpu;
        a.p[5]  = st.cpu_to_gpu;
        a.p[6]  = st.last_selected_step;
        a.p[7]  = k_f32;
        a.p[8]  = v_f32;
        a.p[9]  = d_pos_ptr;
        a.p[10] = st.d_seq_len_ptr();
        a.p[11] = d_step_ptr;
        a.p[12] = st.d_eff_pos_ptr();
        a.p[13] = is_q8_hot ? st.hot_k_scale : nullptr;
        a.p[14] = is_q8_hot ? st.hot_v_scale : nullptr;
        a.n[0]  = static_pos;
        a.n[1]  = cfg.n_head_kv;
        a.n[2]  = cfg.resident_blocks();
        a.n[3]  = cfg.max_blocks();
        a.n[4]  = cfg.block_size;
        a.n[5]  = cfg.head_dim;
        a.n[6]  = cfg.max_seq_len;
        a.i64[0] = static_step;

        ResBuilder rb;
        if (is_q8_hot) {
            rb.add(st.hot_k_q8, gpu::metal::Access::W);
            rb.add(st.hot_v_q8, gpu::metal::Access::W);
            rb.add(st.hot_k_scale, gpu::metal::Access::W);
            rb.add(st.hot_v_scale, gpu::metal::Access::W);
        } else {
            rb.add(st.hot_k, gpu::metal::Access::W);
            rb.add(st.hot_v, gpu::metal::Access::W);
        }
        rb.add(st.tail_k_min, gpu::metal::Access::RW);
        rb.add(st.tail_k_max, gpu::metal::Access::RW);
        rb.add(st.gpu_to_cpu, gpu::metal::Access::RW);
        rb.add(st.cpu_to_gpu, gpu::metal::Access::RW);
        rb.add(st.last_selected_step, gpu::metal::Access::W);
        rb.add(k_f32, gpu::metal::Access::R);
        rb.add(v_f32, gpu::metal::Access::R);
        rb.add(d_pos_ptr, gpu::metal::Access::R);
        rb.add(st.d_scalars, gpu::metal::Access::RW);
        run_kernel(is_q8_hot ? "bkv_append_decode_token_q8" : "bkv_append_decode_token",
                   a, stream, {1, 1, 1}, 256, rb);
    }

    void launch_score(int32_t slot, const float* q_dev, float* out_dev,
                      int32_t elig_start, int32_t elig_end, const int32_t* d_seq_len_ptr,
                      gpu::Stream stream) {
        LayerState& st = layers[static_cast<size_t>(slot)];
        if (cfg.index_mode == BasinIndexMode::kQuestInt8 && st.idx_k_min == nullptr)
            throw std::logic_error("BasinKV: launch_score on a layer without a block summary index "
                                   "(it must be scored through submit_select_from_scores)");
        if (cfg.index_mode == BasinIndexMode::kSphereInt4 && st.sphere_packed == nullptr)
            throw std::logic_error("BasinKV: launch_score on a layer without a block summary index "
                                   "(it must be scored through submit_select_from_scores)");
        const int32_t M  = cfg.max_blocks();
        const int32_t G  = cfg.gqa_group();
        const int32_t rm = static_cast<int32_t>(cfg.gqa_reduce);
        if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
            BasinArgs a;
            a.p[0] = q_dev;
            a.p[1] = st.sphere_packed;
            a.p[2] = st.sphere_scale;
            a.p[3] = st.sphere_radii;
            a.p[4] = d_wht_signs;
            a.p[5] = out_dev;
            a.p[6] = d_seq_len_ptr;
            a.n[0] = cfg.n_head_q;
            a.n[1] = cfg.n_head_kv;
            a.n[2] = M;
            a.n[3] = cfg.block_size;
            a.n[4] = cfg.local_blocks;
            a.n[5] = cfg.effective_rope_dim();
            a.n[6] = elig_start;
            a.n[7] = elig_end;
            a.n[8] = rm;
            a.f[0] = cfg.sphere_beta;

            ResBuilder rb;
            rb.add(q_dev, gpu::metal::Access::R);
            rb.add(st.sphere_packed, gpu::metal::Access::R);
            rb.add(st.sphere_scale, gpu::metal::Access::R);
            rb.add(st.sphere_radii, gpu::metal::Access::R);
            rb.add(d_wht_signs, gpu::metal::Access::R);
            rb.add(out_dev, gpu::metal::Access::W);
            rb.add(d_seq_len_ptr, gpu::metal::Access::R);

            const char* kname = pick_wht_kernel(cfg.head_dim,
                "bkv_sphere_score_64", "bkv_sphere_score_128", "bkv_sphere_score_192",
                "bkv_sphere_score_256", "bkv_sphere_score_320", "bkv_sphere_score_512");
            run_kernel(kname, a, stream, {grid_div(M, 64), static_cast<uint32_t>(cfg.n_head_kv), 1}, 256, rb);
        } else {
            BasinArgs a;
            a.p[0] = q_dev;
            a.p[1] = st.idx_k_min;
            a.p[2] = st.idx_k_max;
            a.p[3] = st.idx_smin;
            a.p[4] = st.idx_smax;
            a.p[5] = out_dev;
            a.p[6] = d_seq_len_ptr;
            a.n[0] = cfg.n_head_q;
            a.n[1] = cfg.n_head_kv;
            a.n[2] = M;
            a.n[3] = cfg.block_size;
            a.n[4] = cfg.local_blocks;
            a.n[5] = cfg.head_dim;
            a.n[6] = elig_start;
            a.n[7] = elig_end;
            a.n[8] = rm;
            a.f[0] = cfg.effective_alpha();

            ResBuilder rb;
            rb.add(q_dev, gpu::metal::Access::R);
            rb.add(st.idx_k_min, gpu::metal::Access::R);
            rb.add(st.idx_k_max, gpu::metal::Access::R);
            rb.add(st.idx_smin, gpu::metal::Access::R);
            rb.add(st.idx_smax, gpu::metal::Access::R);
            rb.add(out_dev, gpu::metal::Access::W);
            rb.add(d_seq_len_ptr, gpu::metal::Access::R);

            const char* kname = "bkv_quest_score_general";
            if (cfg.head_dim == 256 && G * 256 <= 2048)      kname = "bkv_quest_score_256";
            else if (cfg.head_dim == 128 && G * 128 <= 2048) kname = "bkv_quest_score_128";
            run_kernel(kname, a, stream, {grid_div(M, 32), static_cast<uint32_t>(cfg.n_head_kv), 1}, 256, rb);
        }
    }

    void launch_uva_gather(LayerState& st, int32_t eff_cap, gpu::Stream stream) {
        const uint32_t gx = static_cast<uint32_t>(cfg.n_head_kv * eff_cap);
        const bool is_q8_hot = cfg.hot_is_q8();
        int8_t* ck  = cold_dev_k(st);
        int8_t* cv  = cold_dev_v(st);
        float*  csk = cold_dev_sk(st);
        float*  csv = cold_dev_sv(st);
        BasinArgs a;
        a.p[0]  = ck;
        a.p[1]  = cv;
        a.p[2]  = csk;
        a.p[3]  = csv;
        a.p[4]  = is_q8_hot ? static_cast<const void*>(st.hot_k_q8) : static_cast<const void*>(st.hot_k);
        a.p[5]  = is_q8_hot ? static_cast<const void*>(st.hot_v_q8) : static_cast<const void*>(st.hot_v);
        a.p[6]  = st.src_cpu_blocks;
        a.p[7]  = st.dst_gpu_slots;
        a.p[8]  = st.admit_valid;
        a.p[9]  = d_wht_signs;
        a.p[10] = is_paged ? st.d_block_table : nullptr;
        a.p[11] = is_q8_hot ? st.hot_k_scale : nullptr;
        a.p[12] = is_q8_hot ? st.hot_v_scale : nullptr;
        a.n[0]  = cfg.n_head_kv;
        a.n[1]  = eff_cap;
        a.n[2]  = cfg.max_blocks();
        a.n[3]  = cfg.resident_blocks();
        a.n[4]  = cfg.block_size;
        a.n[5]  = cfg.head_dim;
        a.n[6]  = pool_cap;

        ResBuilder rb;
        rb.add(ck, gpu::metal::Access::R);
        rb.add(cv, gpu::metal::Access::R);
        rb.add(csk, gpu::metal::Access::R);
        rb.add(csv, gpu::metal::Access::R);
        if (is_q8_hot) {
            rb.add(st.hot_k_q8, gpu::metal::Access::W);
            rb.add(st.hot_v_q8, gpu::metal::Access::W);
            rb.add(st.hot_k_scale, gpu::metal::Access::W);
            rb.add(st.hot_v_scale, gpu::metal::Access::W);
        } else {
            rb.add(st.hot_k, gpu::metal::Access::W);
            rb.add(st.hot_v, gpu::metal::Access::W);
        }
        rb.add(st.src_cpu_blocks, gpu::metal::Access::R);
        rb.add(st.dst_gpu_slots, gpu::metal::Access::R);
        rb.add(st.admit_valid, gpu::metal::Access::R);
        if (is_paged) rb.add(st.d_block_table, gpu::metal::Access::R);
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            rb.add(d_wht_signs, gpu::metal::Access::R);
            const char* kname = is_q8_hot
                ? pick_wht_kernel(cfg.head_dim,
                    "bkv_uva_gather_wht4_q8_64", "bkv_uva_gather_wht4_q8_128", "bkv_uva_gather_wht4_q8_192",
                    "bkv_uva_gather_wht4_q8_256", "bkv_uva_gather_wht4_q8_320", "bkv_uva_gather_wht4_q8_512")
                : pick_wht_kernel(cfg.head_dim,
                    "bkv_uva_gather_wht4_64", "bkv_uva_gather_wht4_128", "bkv_uva_gather_wht4_192",
                    "bkv_uva_gather_wht4_256", "bkv_uva_gather_wht4_320", "bkv_uva_gather_wht4_512");
            run_kernel(kname, a, stream, {gx, 1, 1}, 256, rb);
        } else {
            run_kernel(is_q8_hot ? "bkv_uva_gather_i8_q8" : "bkv_uva_gather_i8", a, stream, {gx, 1, 1}, 256, rb);
        }
    }

    void launch_staged_gather(LayerState& st, int32_t m, gpu::Stream stream) {
        const bool is_q8_hot = cfg.hot_is_q8();
        BasinArgs a;
        a.p[0]  = stage_k_dev;
        a.p[1]  = stage_v_dev;
        a.p[2]  = stage_sk_dev;
        a.p[3]  = stage_sv_dev;
        a.p[4]  = stage_h_dev;
        a.p[5]  = stage_s_dev;
        a.p[6]  = is_q8_hot ? static_cast<const void*>(st.hot_k_q8) : static_cast<const void*>(st.hot_k);
        a.p[7]  = is_q8_hot ? static_cast<const void*>(st.hot_v_q8) : static_cast<const void*>(st.hot_v);
        a.p[8]  = d_wht_signs;
        a.p[9]  = is_q8_hot ? st.hot_k_scale : nullptr;
        a.p[10] = is_q8_hot ? st.hot_v_scale : nullptr;
        a.n[0]  = m;
        a.n[1]  = cfg.n_head_kv;
        a.n[2]  = cfg.resident_blocks();
        a.n[3]  = cfg.block_size;
        a.n[4]  = cfg.head_dim;

        ResBuilder rb;
        rb.add(stage_k_dev, gpu::metal::Access::R);
        rb.add(stage_v_dev, gpu::metal::Access::R);
        rb.add(stage_sk_dev, gpu::metal::Access::R);
        rb.add(stage_sv_dev, gpu::metal::Access::R);
        rb.add(stage_h_dev, gpu::metal::Access::R);
        rb.add(stage_s_dev, gpu::metal::Access::R);
        if (is_q8_hot) {
            rb.add(st.hot_k_q8, gpu::metal::Access::W);
            rb.add(st.hot_v_q8, gpu::metal::Access::W);
            rb.add(st.hot_k_scale, gpu::metal::Access::W);
            rb.add(st.hot_v_scale, gpu::metal::Access::W);
        } else {
            rb.add(st.hot_k, gpu::metal::Access::W);
            rb.add(st.hot_v, gpu::metal::Access::W);
        }
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            rb.add(d_wht_signs, gpu::metal::Access::R);
            const char* kname = is_q8_hot
                ? pick_wht_kernel(cfg.head_dim,
                    "bkv_staged_gather_wht4_q8_64", "bkv_staged_gather_wht4_q8_128", "bkv_staged_gather_wht4_q8_192",
                    "bkv_staged_gather_wht4_q8_256", "bkv_staged_gather_wht4_q8_320", "bkv_staged_gather_wht4_q8_512")
                : pick_wht_kernel(cfg.head_dim,
                    "bkv_staged_gather_wht4_64", "bkv_staged_gather_wht4_128", "bkv_staged_gather_wht4_192",
                    "bkv_staged_gather_wht4_256", "bkv_staged_gather_wht4_320", "bkv_staged_gather_wht4_512");
            run_kernel(kname, a, stream, {static_cast<uint32_t>(m), 1, 1}, 256, rb);
        } else {
            run_kernel(is_q8_hot ? "bkv_staged_gather_i8_q8" : "bkv_staged_gather_i8",
                       a, stream, {static_cast<uint32_t>(m), 1, 1}, 256, rb);
        }
    }

    void run_non_uva_gather(LayerState& st, int32_t eff_cap, gpu::Stream stream) {
        const int32_t total_tasks = cfg.n_head_kv * eff_cap;
        std::vector<int32_t> h_src(static_cast<size_t>(total_tasks));
        std::vector<int32_t> h_dst(static_cast<size_t>(total_tasks));
        std::vector<uint8_t> h_val(static_cast<size_t>(total_tasks));
        bck(gpu::memcpy_async(h_src.data(), st.src_cpu_blocks, h_src.size() * sizeof(int32_t), gpu::kDeviceToHost, stream), "non-uva src");
        bck(gpu::memcpy_async(h_dst.data(), st.dst_gpu_slots,  h_dst.size() * sizeof(int32_t), gpu::kDeviceToHost, stream), "non-uva dst");
        bck(gpu::memcpy_async(h_val.data(), st.admit_valid,    h_val.size() * sizeof(uint8_t), gpu::kDeviceToHost, stream), "non-uva val");
        bck(gpu::stream_synchronize(stream), "non-uva plan sync");

        const int32_t M  = cfg.max_blocks();
        const int32_t W  = cfg.resident_blocks();
        const int32_t B  = cfg.block_size;
        const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
        const size_t  be = static_cast<size_t>(B) * hd;

        int8_t* hk_base = cold_host_k(st);
        int8_t* hv_base = cold_host_v(st);
        float*  sk_base = cold_host_sk(st);
        float*  sv_base = cold_host_sv(st);
        std::vector<int8_t>  pk, pv;
        std::vector<float>   psk, psv;
        std::vector<int32_t> ph, ps;
        for (int32_t t = 0; t < total_tasks; ++t) {
            if (!h_val[static_cast<size_t>(t)]) continue;
            const int32_t h  = t / eff_cap;
            const int32_t sb = h_src[static_cast<size_t>(t)];
            const int32_t ds = h_dst[static_cast<size_t>(t)];
            if (h < 0 || h >= cfg.n_head_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) continue;
            size_t idx = 0;
            if (!host_block_index(st, h, sb, idx)) continue;
            const size_t cur = ph.size();
            pk.resize((cur + 1) * be);
            pv.resize((cur + 1) * be);
            psk.resize((cur + 1) * static_cast<size_t>(B));
            psv.resize((cur + 1) * static_cast<size_t>(B));
            std::memcpy(pk.data() + cur * be, hk_base + idx * be, be);
            std::memcpy(pv.data() + cur * be, hv_base + idx * be, be);
            std::memcpy(psk.data() + cur * static_cast<size_t>(B), sk_base + idx * static_cast<size_t>(B), static_cast<size_t>(B) * sizeof(float));
            std::memcpy(psv.data() + cur * static_cast<size_t>(B), sv_base + idx * static_cast<size_t>(B), static_cast<size_t>(B) * sizeof(float));
            ph.push_back(h);
            ps.push_back(ds);
        }
        const int32_t n_valid = static_cast<int32_t>(ph.size());
        if (n_valid <= 0) return;
        for (int32_t off = 0; off < n_valid; off += stage_cap_blks) {
            const int32_t m = std::min(n_valid - off, stage_cap_blks);
            bck(gpu::memcpy_async(stage_k_dev,  pk.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, gpu::kHostToDevice, stream), "non-uva h2d k");
            bck(gpu::memcpy_async(stage_v_dev,  pv.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, gpu::kHostToDevice, stream), "non-uva h2d v");
            bck(gpu::memcpy_async(stage_sk_dev, psk.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), gpu::kHostToDevice, stream), "non-uva h2d sk");
            bck(gpu::memcpy_async(stage_sv_dev, psv.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), gpu::kHostToDevice, stream), "non-uva h2d sv");
            bck(gpu::memcpy_async(stage_h_dev,  ph.data() + off, static_cast<size_t>(m) * sizeof(int32_t), gpu::kHostToDevice, stream), "non-uva h2d h");
            bck(gpu::memcpy_async(stage_s_dev,  ps.data() + off, static_cast<size_t>(m) * sizeof(int32_t), gpu::kHostToDevice, stream), "non-uva h2d s");
            launch_staged_gather(st, m, stream);
            bck(gpu::stream_synchronize(stream), "non-uva chunk sync");
        }
    }

    void launch_seal_prefill_blocks(LayerState& st, const float* k_f32, const float* v_f32,
                                    int32_t blk0, int32_t n_blks, int32_t in_tok_offset, gpu::Stream stream,
                                    bool write_host = true) {
        if (n_blks <= 0) return;
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;

        auto dispatch_one = [&](int8_t* ck, int8_t* cv, float* csk, float* csv,
                                const int32_t* blk_tbl,
                                int32_t cpu_M, int32_t b0, int32_t cb0, int32_t nb, int32_t ito) {
            BasinArgs a;
            a.p[0] = k_f32;
            a.p[1] = write_host ? v_f32 : nullptr;
            a.p[2] = ck;
            a.p[3] = cv;
            a.p[4] = csk;
            a.p[5] = csv;
            if (is_sphere) {
                a.p[6] = st.sphere_packed;
                a.p[7] = st.sphere_scale;
                a.p[8] = st.sphere_radii;
            } else {
                a.p[6] = st.idx_k_min;
                a.p[7] = st.idx_k_max;
                a.p[8] = st.idx_smin;
                a.p[9] = st.idx_smax;
            }
            a.p[10] = d_wht_signs;
            a.p[11] = blk_tbl;
            a.n[0]  = cfg.n_head_kv;
            a.n[1]  = cfg.max_blocks();
            a.n[2]  = cpu_M;
            a.n[3]  = cfg.block_size;
            a.n[4]  = cfg.head_dim;
            a.n[5]  = cfg.effective_rope_dim();
            a.n[6]  = b0;
            a.n[7]  = cb0;
            a.n[8]  = nb;
            a.n[9]  = ito;
            a.n[10] = is_sphere ? 1 : 0;
            a.n[11] = is_wht4 ? 1 : 0;
            a.n[12] = write_host ? 1 : 0;
            a.n[13] = pool_cap;

            ResBuilder rb;
            rb.add(k_f32, gpu::metal::Access::R);
            rb.add(write_host ? v_f32 : nullptr, gpu::metal::Access::R);
            rb.add(ck, gpu::metal::Access::W);
            rb.add(cv, gpu::metal::Access::W);
            rb.add(csk, gpu::metal::Access::W);
            rb.add(csv, gpu::metal::Access::W);
            if (is_sphere) {
                rb.add(st.sphere_packed, gpu::metal::Access::W);
                rb.add(st.sphere_scale, gpu::metal::Access::W);
                rb.add(st.sphere_radii, gpu::metal::Access::W);
            } else {
                rb.add(st.idx_k_min, gpu::metal::Access::W);
                rb.add(st.idx_k_max, gpu::metal::Access::W);
                rb.add(st.idx_smin, gpu::metal::Access::W);
                rb.add(st.idx_smax, gpu::metal::Access::W);
            }
            rb.add(d_wht_signs, gpu::metal::Access::R);
            rb.add(blk_tbl, gpu::metal::Access::R);

            const gpu::metal::Grid grid{static_cast<uint32_t>(nb), static_cast<uint32_t>(cfg.n_head_kv), 1};
            if (!is_sphere && !is_wht4) {
                const size_t smem = static_cast<size_t>(2 * cfg.head_dim) * sizeof(float);
                run_kernel("bkv_prefill_seal_quest_i8", a, stream, grid, 256, rb, smem);
            } else {
                const char* kname = pick_wht_kernel(cfg.head_dim,
                    "bkv_prefill_seal_wht_64", "bkv_prefill_seal_wht_128", "bkv_prefill_seal_wht_192",
                    "bkv_prefill_seal_wht_256", "bkv_prefill_seal_wht_320", "bkv_prefill_seal_wht_512");
                run_kernel(kname, a, stream, grid, 256, rb);
            }
        };

        if (!write_host) {
            dispatch_one(nullptr, nullptr, nullptr, nullptr, nullptr,
                         cfg.max_blocks(), blk0, blk0, n_blks, in_tok_offset);
        } else if (use_uva) {
            dispatch_one(cold_dev_k(st), cold_dev_v(st), cold_dev_sk(st), cold_dev_sv(st),
                         is_paged ? st.d_block_table : nullptr,
                         is_paged ? pool_cap : cfg.max_blocks(), blk0, blk0, n_blks, in_tok_offset);
        } else {
            const int32_t M  = cfg.max_blocks();
            const int32_t B  = cfg.block_size;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, stage_cap_blks / cfg.n_head_kv);
            int8_t* hk_base = cold_host_k(st);
            int8_t* hv_base = cold_host_v(st);
            float*  sk_base = cold_host_sk(st);
            float*  sv_base = cold_host_sv(st);
            for (int32_t off = 0; off < n_blks; off += max_tile) {
                const int32_t nb = std::min(n_blks - off, max_tile);
                dispatch_one(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, nullptr,
                             nb, blk0 + off, 0, nb, in_tok_offset + off * B);
                if (is_paged) {
                    for (int32_t bi = 0; bi < nb; ++bi) {
                        const int32_t lb = blk0 + off + bi;
                        for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                            size_t dst_off = 0;
                            if (!host_block_index(st, h, lb, dst_off)) continue;
                            const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(nb) + static_cast<size_t>(bi);
                            bck(gpu::memcpy_async(hk_base + dst_off * be, stage_k_dev + src_off * be, be, gpu::kDeviceToHost, stream), "non-uva paged prefill d2h k");
                            bck(gpu::memcpy_async(hv_base + dst_off * be, stage_v_dev + src_off * be, be, gpu::kDeviceToHost, stream), "non-uva paged prefill d2h v");
                            bck(gpu::memcpy_async(sk_base + dst_off * B, stage_sk_dev + src_off * B, static_cast<size_t>(B) * sizeof(float), gpu::kDeviceToHost, stream), "non-uva paged prefill d2h sk");
                            bck(gpu::memcpy_async(sv_base + dst_off * B, stage_sv_dev + src_off * B, static_cast<size_t>(B) * sizeof(float), gpu::kDeviceToHost, stream), "non-uva paged prefill d2h sv");
                        }
                    }
                } else {
                    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                        const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk0 + off);
                        const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(nb);
                        bck(gpu::memcpy_async(hk_base + dst_off * be, stage_k_dev + src_off * be, static_cast<size_t>(nb) * be, gpu::kDeviceToHost, stream), "non-uva prefill d2h k");
                        bck(gpu::memcpy_async(hv_base + dst_off * be, stage_v_dev + src_off * be, static_cast<size_t>(nb) * be, gpu::kDeviceToHost, stream), "non-uva prefill d2h v");
                        bck(gpu::memcpy_async(sk_base + dst_off * B, stage_sk_dev + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), gpu::kDeviceToHost, stream), "non-uva prefill d2h sk");
                        bck(gpu::memcpy_async(sv_base + dst_off * B, stage_sv_dev + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), gpu::kDeviceToHost, stream), "non-uva prefill d2h sv");
                    }
                }
                bck(gpu::stream_synchronize(stream), "non-uva prefill sync");
            }
        }
    }

    void launch_seal_hot_slot(LayerState& st, int32_t src_slot, int32_t blk, gpu::Stream stream) {
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const bool is_q8_hot = cfg.hot_is_q8();
        const int32_t phys   = is_paged ? cow_prepare_write_block(st, blk, /*preserve_rows=*/0, stream) : blk;

        auto dispatch_one = [&](int8_t* ck, int8_t* cv, float* csk, float* csv,
                                int32_t cpu_M, int32_t host_blk, bool paged_bm) {
            BasinArgs a;
            a.p[0] = is_q8_hot ? static_cast<const void*>(st.hot_k_q8) : static_cast<const void*>(st.hot_k);
            a.p[1] = is_q8_hot ? static_cast<const void*>(st.hot_v_q8) : static_cast<const void*>(st.hot_v);
            a.p[2] = ck;
            a.p[3] = cv;
            a.p[4] = csk;
            a.p[5] = csv;
            if (is_sphere) {
                a.p[6] = st.sphere_packed;
                a.p[7] = st.sphere_scale;
                a.p[8] = st.sphere_radii;
            } else {
                a.p[6] = st.idx_k_min;
                a.p[7] = st.idx_k_max;
                a.p[8] = st.idx_smin;
                a.p[9] = st.idx_smax;
            }
            a.p[10] = d_wht_signs;
            a.p[11] = is_q8_hot ? st.hot_k_scale : nullptr;
            a.p[12] = is_q8_hot ? st.hot_v_scale : nullptr;
            a.n[0]  = cfg.n_head_kv;
            a.n[1]  = cfg.max_blocks();
            a.n[2]  = cpu_M;
            a.n[3]  = cfg.block_size;
            a.n[4]  = cfg.head_dim;
            a.n[5]  = cfg.effective_rope_dim();
            a.n[6]  = src_slot;
            a.n[7]  = blk;
            a.n[8]  = host_blk;
            a.n[9]  = is_sphere ? 1 : 0;
            a.n[10] = is_wht4 ? 1 : 0;
            a.n[11] = paged_bm ? 1 : 0;

            ResBuilder rb;
            if (is_q8_hot) {
                rb.add(st.hot_k_q8, gpu::metal::Access::R);
                rb.add(st.hot_v_q8, gpu::metal::Access::R);
                rb.add(st.hot_k_scale, gpu::metal::Access::R);
                rb.add(st.hot_v_scale, gpu::metal::Access::R);
            } else {
                rb.add(st.hot_k, gpu::metal::Access::R);
                rb.add(st.hot_v, gpu::metal::Access::R);
            }
            rb.add(ck, gpu::metal::Access::W);
            rb.add(cv, gpu::metal::Access::W);
            rb.add(csk, gpu::metal::Access::W);
            rb.add(csv, gpu::metal::Access::W);
            if (is_sphere) {
                rb.add(st.sphere_packed, gpu::metal::Access::W);
                rb.add(st.sphere_scale, gpu::metal::Access::W);
                rb.add(st.sphere_radii, gpu::metal::Access::W);
            } else {
                rb.add(st.idx_k_min, gpu::metal::Access::W);
                rb.add(st.idx_k_max, gpu::metal::Access::W);
                rb.add(st.idx_smin, gpu::metal::Access::W);
                rb.add(st.idx_smax, gpu::metal::Access::W);
            }
            rb.add(d_wht_signs, gpu::metal::Access::R);

            const gpu::metal::Grid grid{static_cast<uint32_t>(cfg.n_head_kv), 1, 1};
            if (!is_sphere && !is_wht4) {
                const size_t smem = static_cast<size_t>(2 * cfg.head_dim) * sizeof(float);
                run_kernel(is_q8_hot ? "bkv_seal_hot_slot_quest_i8_q8" : "bkv_seal_hot_slot_quest_i8",
                           a, stream, grid, 256, rb, smem);
            } else {
                const char* kname = is_q8_hot
                    ? pick_wht_kernel(cfg.head_dim,
                        "bkv_seal_hot_slot_wht_q8_64", "bkv_seal_hot_slot_wht_q8_128", "bkv_seal_hot_slot_wht_q8_192",
                        "bkv_seal_hot_slot_wht_q8_256", "bkv_seal_hot_slot_wht_q8_320", "bkv_seal_hot_slot_wht_q8_512")
                    : pick_wht_kernel(cfg.head_dim,
                        "bkv_seal_hot_slot_wht_64", "bkv_seal_hot_slot_wht_128", "bkv_seal_hot_slot_wht_192",
                        "bkv_seal_hot_slot_wht_256", "bkv_seal_hot_slot_wht_320", "bkv_seal_hot_slot_wht_512");
                run_kernel(kname, a, stream, grid, 256, rb);
            }
        };

        if (use_uva) {
            dispatch_one(cold_dev_k(st), cold_dev_v(st), cold_dev_sk(st), cold_dev_sv(st),
                         is_paged ? pool_cap : cfg.max_blocks(), phys, is_paged);
        } else {
            dispatch_one(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, 1, 0, false);
            const int32_t B  = cfg.block_size;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            int8_t* hk_base = cold_host_k(st);
            int8_t* hv_base = cold_host_v(st);
            float*  sk_base = cold_host_sk(st);
            float*  sv_base = cold_host_sv(st);
            for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                size_t dst_off = 0;
                if (!host_block_index(st, h, blk, dst_off)) continue;
                bck(gpu::memcpy_async(hk_base + dst_off * be, stage_k_dev + static_cast<size_t>(h) * be, be, gpu::kDeviceToHost, stream), "non-uva slot d2h k");
                bck(gpu::memcpy_async(hv_base + dst_off * be, stage_v_dev + static_cast<size_t>(h) * be, be, gpu::kDeviceToHost, stream), "non-uva slot d2h v");
                bck(gpu::memcpy_async(sk_base + dst_off * B, stage_sk_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), gpu::kDeviceToHost, stream), "non-uva slot d2h sk");
                bck(gpu::memcpy_async(sv_base + dst_off * B, stage_sv_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), gpu::kDeviceToHost, stream), "non-uva slot d2h sv");
            }
            bck(gpu::stream_synchronize(stream), "non-uva slot sync");
        }
    }

    void rebuild_hot_slab_for_len(int32_t slot, int32_t new_seq_len, bool preserve_sparse,
                                  int32_t preserve_open_tail_from_slot, gpu::Stream stream) {
        LayerState& st = layers[static_cast<size_t>(slot)];
        const int32_t H = cfg.n_head_kv;
        const int32_t W = cfg.resident_blocks();
        const int32_t M = cfg.max_blocks();
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        const int32_t sink   = cfg.sink_blocks;
        const int32_t local  = cfg.local_blocks;
        const int32_t lstart = cfg.local_slot_start();
        const int32_t tslot  = cfg.tail_slot();
        const int32_t row_elems = H * D;

        std::vector<int32_t> old_g2c;
        if (preserve_sparse && new_seq_len > W * B) {
            old_g2c.resize(static_cast<size_t>(H) * static_cast<size_t>(W), -1);
            bck(gpu::memcpy_async(old_g2c.data(), st.gpu_to_cpu, old_g2c.size() * sizeof(int32_t),
                                  gpu::kDeviceToHost, stream), "reseed read g2c");
            bck(gpu::stream_synchronize(stream), "reseed sync g2c");
        }

        const int32_t full_blks  = new_seq_len / B;
        const int32_t open_valid = new_seq_len % B;
        const int32_t n_blks     = (new_seq_len + B - 1) / B;
        const int32_t last_blk   = (new_seq_len > 0) ? ((new_seq_len - 1) / B) : -1;
        const int32_t target_tail_slot = (new_seq_len <= W * B) ? last_blk : tslot;

        std::vector<uint16_t> saved_tail_k, saved_tail_v;
        std::vector<int8_t>   saved_tail_k_q8, saved_tail_v_q8;
        std::vector<uint16_t> saved_tail_ks, saved_tail_vs;
        const bool is_q8_hot = cfg.hot_is_q8();
        const int32_t row_scales = row_elems >> 5;
        if (open_valid > 0 && preserve_open_tail_from_slot >= 0) {
            if (is_q8_hot) {
                const size_t n_c = static_cast<size_t>(open_valid) * static_cast<size_t>(row_elems);
                const size_t n_s = static_cast<size_t>(open_valid) * static_cast<size_t>(row_scales);
                saved_tail_k_q8.resize(n_c);
                saved_tail_v_q8.resize(n_c);
                saved_tail_ks.resize(n_s);
                saved_tail_vs.resize(n_s);
                const size_t src_off    = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                const size_t sc_src_off = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_scales);
                bck(gpu::memcpy_async(saved_tail_k_q8.data(), st.hot_k_q8 + src_off, n_c, gpu::kDeviceToHost, stream), "save open tail k_q8");
                bck(gpu::memcpy_async(saved_tail_v_q8.data(), st.hot_v_q8 + src_off, n_c, gpu::kDeviceToHost, stream), "save open tail v_q8");
                bck(gpu::memcpy_async(saved_tail_ks.data(), st.hot_k_scale + sc_src_off, n_s * sizeof(uint16_t), gpu::kDeviceToHost, stream), "save open tail ks");
                bck(gpu::memcpy_async(saved_tail_vs.data(), st.hot_v_scale + sc_src_off, n_s * sizeof(uint16_t), gpu::kDeviceToHost, stream), "save open tail vs");
                bck(gpu::stream_synchronize(stream), "save open tail q8 sync");
            } else {
                const size_t n_h = static_cast<size_t>(open_valid) * static_cast<size_t>(row_elems);
                saved_tail_k.resize(n_h);
                saved_tail_v.resize(n_h);
                const size_t src_off = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                bck(gpu::memcpy_async(saved_tail_k.data(), st.hot_k + src_off, n_h * sizeof(uint16_t), gpu::kDeviceToHost, stream), "save open tail k");
                bck(gpu::memcpy_async(saved_tail_v.data(), st.hot_v + src_off, n_h * sizeof(uint16_t), gpu::kDeviceToHost, stream), "save open tail v");
                bck(gpu::stream_synchronize(stream), "save open tail sync");
            }
        }

        std::vector<int32_t> g2c(static_cast<size_t>(H) * static_cast<size_t>(W), -1);
        std::vector<int32_t> c2g(static_cast<size_t>(H) * static_cast<size_t>(M), -1);
        std::vector<int64_t> lrs(static_cast<size_t>(H) * static_cast<size_t>(W), st.step);

        if (new_seq_len > 0) {
            if (new_seq_len <= W * B) {
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t b = 0; b < n_blks; ++b) {
                        g2c[static_cast<size_t>(h) * W + b] = b;
                        c2g[static_cast<size_t>(h) * M + b] = b;
                    }
                }
            } else {
                const int32_t ring_start_blk = last_blk - (local - 1);
                for (int32_t h = 0; h < H; ++h) {
                    int32_t* g_row = g2c.data() + static_cast<size_t>(h) * W;
                    int32_t* c_row = c2g.data() + static_cast<size_t>(h) * M;
                    for (int32_t b = 0; b < sink; ++b) {
                        g_row[b] = b;
                        c_row[b] = b;
                    }
                    for (int32_t b = ring_start_blk; b < last_blk; ++b) {
                        int32_t rs = canonical_ring_slot(b, lstart, local);
                        g_row[rs] = b;
                        c_row[b]  = rs;
                    }
                    g_row[tslot]    = last_blk;
                    c_row[last_blk] = tslot;

                    if (!old_g2c.empty()) {
                        const int32_t* og = old_g2c.data() + static_cast<size_t>(h) * W;
                        for (int32_t s = sink; s < lstart; ++s) {
                            int32_t b = og[s];
                            if (b >= sink && b < ring_start_blk && c_row[b] < 0) {
                                g_row[s] = b;
                                c_row[b] = s;
                            }
                        }
                    }
                    int32_t cand = ring_start_blk - 1;
                    for (int32_t s = sink; s < lstart; ++s) {
                        if (g_row[s] >= 0) continue;
                        while (cand >= sink && c_row[cand] >= 0) --cand;
                        if (cand >= sink) {
                            g_row[s] = cand;
                            c_row[cand] = s;
                            --cand;
                        }
                    }
                }
            }
        }

        bck(gpu::memcpy_async(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), gpu::kHostToDevice, stream), "reseed g2c");
        bck(gpu::memcpy_async(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), gpu::kHostToDevice, stream), "reseed c2g");
        bck(gpu::memcpy_async(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), gpu::kHostToDevice, stream), "reseed lrs");

        if (full_blks > 0) {
            if (use_uva) {
                int8_t* ck  = cold_dev_k(st);
                int8_t* cv  = cold_dev_v(st);
                float*  csk = cold_dev_sk(st);
                float*  csv = cold_dev_sv(st);
                BasinArgs a;
                a.p[0]  = ck;
                a.p[1]  = cv;
                a.p[2]  = csk;
                a.p[3]  = csv;
                a.p[4]  = st.gpu_to_cpu;
                a.p[5]  = is_q8_hot ? static_cast<const void*>(st.hot_k_q8) : static_cast<const void*>(st.hot_k);
                a.p[6]  = is_q8_hot ? static_cast<const void*>(st.hot_v_q8) : static_cast<const void*>(st.hot_v);
                a.p[7]  = d_wht_signs;
                a.p[8]  = is_paged ? st.d_block_table : nullptr;
                a.p[9]  = is_q8_hot ? st.hot_k_scale : nullptr;
                a.p[10] = is_q8_hot ? st.hot_v_scale : nullptr;
                a.n[0]  = H;
                a.n[1]  = M;
                a.n[2]  = W;
                a.n[3]  = B;
                a.n[4]  = D;
                a.n[5]  = full_blks;
                a.n[6]  = pool_cap;

                ResBuilder rb;
                rb.add(ck, gpu::metal::Access::R);
                rb.add(cv, gpu::metal::Access::R);
                rb.add(csk, gpu::metal::Access::R);
                rb.add(csv, gpu::metal::Access::R);
                rb.add(st.gpu_to_cpu, gpu::metal::Access::R);
                if (is_q8_hot) {
                    rb.add(st.hot_k_q8, gpu::metal::Access::W);
                    rb.add(st.hot_v_q8, gpu::metal::Access::W);
                    rb.add(st.hot_k_scale, gpu::metal::Access::W);
                    rb.add(st.hot_v_scale, gpu::metal::Access::W);
                } else {
                    rb.add(st.hot_k, gpu::metal::Access::W);
                    rb.add(st.hot_v, gpu::metal::Access::W);
                }
                if (is_paged) rb.add(st.d_block_table, gpu::metal::Access::R);
                const gpu::metal::Grid grid{static_cast<uint32_t>(W), static_cast<uint32_t>(H), 1};
                if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                    rb.add(d_wht_signs, gpu::metal::Access::R);
                    const char* kname = is_q8_hot
                        ? pick_wht_kernel(D,
                            "bkv_reseed_wht4_q8_64", "bkv_reseed_wht4_q8_128", "bkv_reseed_wht4_q8_192",
                            "bkv_reseed_wht4_q8_256", "bkv_reseed_wht4_q8_320", "bkv_reseed_wht4_q8_512")
                        : pick_wht_kernel(D,
                            "bkv_reseed_wht4_64", "bkv_reseed_wht4_128", "bkv_reseed_wht4_192",
                            "bkv_reseed_wht4_256", "bkv_reseed_wht4_320", "bkv_reseed_wht4_512");
                    run_kernel(kname, a, stream, grid, 256, rb);
                } else {
                    run_kernel(is_q8_hot ? "bkv_reseed_i8_q8" : "bkv_reseed_i8", a, stream, grid, 256, rb);
                }
            } else {
                const size_t hd = static_cast<size_t>(cfg.host_kv_dim());
                const size_t be = static_cast<size_t>(B) * hd;
                int8_t* hk_base = cold_host_k(st);
                int8_t* hv_base = cold_host_v(st);
                float*  sk_base = cold_host_sk(st);
                float*  sv_base = cold_host_sv(st);
                std::vector<int8_t> pk, pv;
                std::vector<float> psk, psv;
                std::vector<int32_t> ph, ps;
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t s = 0; s < W; ++s) {
                        int32_t blk = g2c[static_cast<size_t>(h) * W + s];
                        if (blk < 0 || blk >= full_blks) continue;
                        size_t idx = 0;
                        if (!host_block_index(st, h, blk, idx)) continue;
                        const size_t cur = ph.size();
                        pk.resize((cur + 1) * be); pv.resize((cur + 1) * be);
                        psk.resize((cur + 1) * B); psv.resize((cur + 1) * B);
                        std::memcpy(pk.data() + cur * be, hk_base + idx * be, be);
                        std::memcpy(pv.data() + cur * be, hv_base + idx * be, be);
                        std::memcpy(psk.data() + cur * B, sk_base + idx * B, static_cast<size_t>(B) * sizeof(float));
                        std::memcpy(psv.data() + cur * B, sv_base + idx * B, static_cast<size_t>(B) * sizeof(float));
                        ph.push_back(h); ps.push_back(s);
                    }
                }
                const int32_t nv = static_cast<int32_t>(ph.size());
                for (int32_t off = 0; off < nv; off += stage_cap_blks) {
                    const int32_t m = std::min(nv - off, stage_cap_blks);
                    bck(gpu::memcpy_async(stage_k_dev,  pk.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, gpu::kHostToDevice, stream), "reseed stage k");
                    bck(gpu::memcpy_async(stage_v_dev,  pv.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, gpu::kHostToDevice, stream), "reseed stage v");
                    bck(gpu::memcpy_async(stage_sk_dev, psk.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), gpu::kHostToDevice, stream), "reseed stage sk");
                    bck(gpu::memcpy_async(stage_sv_dev, psv.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), gpu::kHostToDevice, stream), "reseed stage sv");
                    bck(gpu::memcpy_async(stage_h_dev,  ph.data() + off, static_cast<size_t>(m) * sizeof(int32_t), gpu::kHostToDevice, stream), "reseed stage h");
                    bck(gpu::memcpy_async(stage_s_dev,  ps.data() + off, static_cast<size_t>(m) * sizeof(int32_t), gpu::kHostToDevice, stream), "reseed stage s");
                    launch_staged_gather(st, m, stream);
                    bck(gpu::stream_synchronize(stream), "reseed stage sync");
                }
            }
        }

        if (open_valid > 0 && target_tail_slot >= 0) {
            if (is_q8_hot) {
                if (!saved_tail_k_q8.empty()) {
                    const size_t dst_off    = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                    const size_t sc_dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_scales);
                    bck(gpu::memcpy_async(st.hot_k_q8 + dst_off, saved_tail_k_q8.data(), saved_tail_k_q8.size(), gpu::kHostToDevice, stream), "restore tail k_q8");
                    bck(gpu::memcpy_async(st.hot_v_q8 + dst_off, saved_tail_v_q8.data(), saved_tail_v_q8.size(), gpu::kHostToDevice, stream), "restore tail v_q8");
                    bck(gpu::memcpy_async(st.hot_k_scale + sc_dst_off, saved_tail_ks.data(), saved_tail_ks.size() * sizeof(uint16_t), gpu::kHostToDevice, stream), "restore tail ks");
                    bck(gpu::memcpy_async(st.hot_v_scale + sc_dst_off, saved_tail_vs.data(), saved_tail_vs.size() * sizeof(uint16_t), gpu::kHostToDevice, stream), "restore tail vs");
                    bck(gpu::stream_synchronize(stream), "restore tail q8 sync");
                }
                const int32_t rem = B - open_valid;
                if (rem > 0) {
                    dispatch_zero_q8_rows(st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                          static_cast<int64_t>(target_tail_slot) * B + open_valid,
                                          rem, row_elems, stream);
                }
            } else {
                if (!saved_tail_k.empty()) {
                    const size_t dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                    bck(gpu::memcpy_async(st.hot_k + dst_off, saved_tail_k.data(), saved_tail_k.size() * sizeof(uint16_t), gpu::kHostToDevice, stream), "restore tail k");
                    bck(gpu::memcpy_async(st.hot_v + dst_off, saved_tail_v.data(), saved_tail_v.size() * sizeof(uint16_t), gpu::kHostToDevice, stream), "restore tail v");
                }
                const int32_t rem = B - open_valid;
                if (rem > 0) {
                    dispatch_zero_f16_rows(st.hot_k, st.hot_v,
                                           static_cast<int64_t>(target_tail_slot) * B + open_valid,
                                           rem, row_elems, stream);
                }
            }
        }

        if (st.tail_k_min != nullptr) {
            const int32_t valid_in_last = (new_seq_len == 0) ? 0 : (open_valid > 0 ? open_valid : B);
            const int32_t last_slot = (target_tail_slot >= 0) ? target_tail_slot : 0;
            if (is_q8_hot) {
                dispatch_recompute_tail_extrema_q8(st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max,
                                                   H, B, D, last_slot, valid_in_last, stream);
            } else {
                dispatch_recompute_tail_extrema(st.hot_k, st.tail_k_min, st.tail_k_max,
                                                H, B, D, last_slot, valid_in_last, stream);
            }
        }

        st.seq_len = new_seq_len;
        st.flushed_blks = full_blks;
        st.host_valid_rows = std::max(full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        const long long eff = new_seq_len > 0
            ? ((new_seq_len - 1 < W * B) ? static_cast<long long>(new_seq_len - 1)
                                         : static_cast<long long>((W - 1) * B + ((new_seq_len - 1) % B)))
            : 0LL;
        dispatch_set_scalars(st.d_scalars, st.seq_len, st.step, eff, stream);
    }

    void launch_materialize(const int8_t* ck, const int8_t* cv, const float* csk, const float* csv,
                            const uint16_t* hot_k, const uint16_t* hot_v,
                            uint16_t* dst_k, uint16_t* dst_v,
                            const int32_t* block_table,
                            int32_t M_stride, int32_t row0, int32_t count,
                            int32_t flushed_rows, int32_t tail_slot, gpu::Stream stream) {
        const int32_t H = cfg.n_head_kv;
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        BasinArgs a;
        a.p[0] = ck;
        a.p[1] = cv;
        a.p[2] = csk;
        a.p[3] = csv;
        a.p[4] = hot_k;
        a.p[5] = hot_v;
        a.p[6] = dst_k;
        a.p[7] = dst_v;
        a.p[8] = d_wht_signs;
        a.p[9] = block_table;
        a.n[0] = H;
        a.n[1] = M_stride;
        a.n[2] = B;
        a.n[3] = D;
        a.n[4] = row0;
        a.n[5] = count;
        a.n[6] = flushed_rows;
        a.n[7] = tail_slot;
        a.n[8] = pool_cap;

        ResBuilder rb;
        rb.add(ck, gpu::metal::Access::R);
        rb.add(cv, gpu::metal::Access::R);
        rb.add(csk, gpu::metal::Access::R);
        rb.add(csv, gpu::metal::Access::R);
        rb.add(hot_k, gpu::metal::Access::R);
        rb.add(hot_v, gpu::metal::Access::R);
        rb.add(dst_k, gpu::metal::Access::W);
        rb.add(dst_v, gpu::metal::Access::W);
        rb.add(block_table, gpu::metal::Access::R);
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            rb.add(d_wht_signs, gpu::metal::Access::R);
            const char* kname = pick_wht_kernel(D,
                "bkv_materialize_wht4_64", "bkv_materialize_wht4_128", "bkv_materialize_wht4_192",
                "bkv_materialize_wht4_256", "bkv_materialize_wht4_320", "bkv_materialize_wht4_512");
            const int64_t items = static_cast<int64_t>(count) * H;
            run_kernel(kname, a, stream, {grid_div(items, 8), 1, 1}, 256, rb);
        } else {
            run_kernel("bkv_materialize_i8", a, stream,
                       {static_cast<uint32_t>(count), static_cast<uint32_t>(H), 1}, 128, rb);
        }
    }

    void launch_materialize_q8(const int8_t* ck, const int8_t* cv, const float* csk, const float* csv,
                               const int8_t* hot_k_q8, const int8_t* hot_v_q8,
                               const uint16_t* hot_k_scale, const uint16_t* hot_v_scale,
                               uint16_t* dst_k, uint16_t* dst_v,
                               const int32_t* block_table,
                               int32_t M_stride, int32_t row0, int32_t count,
                               int32_t flushed_rows, int32_t tail_slot, gpu::Stream stream) {
        const int32_t H = cfg.n_head_kv;
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        BasinArgs a;
        a.p[0]  = ck;
        a.p[1]  = cv;
        a.p[2]  = csk;
        a.p[3]  = csv;
        a.p[4]  = hot_k_q8;
        a.p[5]  = hot_v_q8;
        a.p[6]  = dst_k;
        a.p[7]  = dst_v;
        a.p[8]  = d_wht_signs;
        a.p[9]  = block_table;
        a.p[10] = hot_k_scale;
        a.p[11] = hot_v_scale;
        a.n[0]  = H;
        a.n[1]  = M_stride;
        a.n[2]  = B;
        a.n[3]  = D;
        a.n[4]  = row0;
        a.n[5]  = count;
        a.n[6]  = flushed_rows;
        a.n[7]  = tail_slot;
        a.n[8]  = pool_cap;

        ResBuilder rb;
        rb.add(ck, gpu::metal::Access::R);
        rb.add(cv, gpu::metal::Access::R);
        rb.add(csk, gpu::metal::Access::R);
        rb.add(csv, gpu::metal::Access::R);
        rb.add(hot_k_q8, gpu::metal::Access::R);
        rb.add(hot_v_q8, gpu::metal::Access::R);
        rb.add(hot_k_scale, gpu::metal::Access::R);
        rb.add(hot_v_scale, gpu::metal::Access::R);
        rb.add(dst_k, gpu::metal::Access::W);
        rb.add(dst_v, gpu::metal::Access::W);
        rb.add(block_table, gpu::metal::Access::R);
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            rb.add(d_wht_signs, gpu::metal::Access::R);
            const char* kname = pick_wht_kernel(D,
                "bkv_materialize_wht4_q8_64", "bkv_materialize_wht4_q8_128", "bkv_materialize_wht4_q8_192",
                "bkv_materialize_wht4_q8_256", "bkv_materialize_wht4_q8_320", "bkv_materialize_wht4_q8_512");
            const int64_t items = static_cast<int64_t>(count) * H;
            run_kernel(kname, a, stream, {grid_div(items, 8), 1, 1}, 256, rb);
        } else {
            run_kernel("bkv_materialize_i8_q8", a, stream,
                       {static_cast<uint32_t>(count), static_cast<uint32_t>(H), 1}, 128, rb);
        }
    }

    // Dequantize [row0, row0 + count) from st's cold host KV and quantize into st's Q8_0 hot slab at dst_hot_row0.
    void materialize_from_host_to_hot_q8(LayerState& st, int32_t row0, int32_t count,
                                         int64_t dst_hot_row0, gpu::Stream ms) {
        if (count <= 0) return;
        const int32_t row_elems = cfg.n_head_kv * cfg.head_dim;
        const size_t  row_bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
        const int32_t chunk_cap = std::min<int32_t>(count, 2048);
        uint16_t *tmp_k = nullptr, *tmp_v = nullptr;
        try {
            bck(gpu::malloc_device(&tmp_k, static_cast<size_t>(chunk_cap) * row_bytes), "mat_host_q8 tmp_k");
            bck(gpu::malloc_device(&tmp_v, static_cast<size_t>(chunk_cap) * row_bytes), "mat_host_q8 tmp_v");
            for (int32_t off = 0; off < count; off += chunk_cap) {
                const int32_t m = std::min(count - off, chunk_cap);
                materialize_from_host_f16(st, row0 + off, m, tmp_k, tmp_v, ms);
                dispatch_copy_f16_to_q8_rows(tmp_k, tmp_v, st.hot_k_q8, st.hot_v_q8,
                                             st.hot_k_scale, st.hot_v_scale,
                                             0, dst_hot_row0 + off, m, row_elems, ms);
                bck(gpu::stream_synchronize(ms), "mat_host_q8 sync");
            }
        } catch (...) {
            (void) gpu::stream_synchronize(ms);
            if (tmp_v) gpu::free_device(tmp_v);
            if (tmp_k) gpu::free_device(tmp_k);
            throw;
        }
        gpu::free_device(tmp_v);
        gpu::free_device(tmp_k);
    }

    // Dequantize [row0, row0 + count) unconditionally from st's cold host KV (never reads st.hot_*).
    void materialize_from_host_f16(const LayerState& st, int32_t row0, int32_t count,
                                   uint16_t* dst_k_f16, uint16_t* dst_v_f16, gpu::Stream ms) {
        if (count <= 0) return;
        const int32_t H = cfg.n_head_kv;
        const int32_t M = cfg.max_blocks();
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (use_uva) {
            launch_materialize(cold_dev_k(st), cold_dev_v(st), cold_dev_sk(st), cold_dev_sv(st),
                               nullptr, nullptr, dst_k_f16, dst_v_f16,
                               is_paged ? st.d_block_table : nullptr,
                               M, row0, count, row0 + count, 0, ms);
        } else {
            const int32_t row_end = row0 + count;
            const int32_t b0 = row0 / B;
            const int32_t b1 = (row_end + B - 1) / B;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, stage_cap_blks / H);
            int8_t* hk_base = cold_host_k(st);
            int8_t* hv_base = cold_host_v(st);
            float*  sk_base = cold_host_sk(st);
            float*  sv_base = cold_host_sv(st);
            for (int32_t blk = b0; blk < b1; blk += max_tile) {
                const int32_t nb = std::min(b1 - blk, max_tile);
                if (is_paged) {
                    for (int32_t bi = 0; bi < nb; ++bi) {
                        const int32_t lb = blk + bi;
                        for (int32_t h = 0; h < H; ++h) {
                            size_t src_off = 0;
                            if (!host_block_index(st, h, lb, src_off)) continue;
                            const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(nb) + static_cast<size_t>(bi);
                            bck(gpu::memcpy_async(stage_k_dev + dst_off * be, hk_base + src_off * be, be, gpu::kHostToDevice, ms), "non-uva paged mat_host k");
                            bck(gpu::memcpy_async(stage_v_dev + dst_off * be, hv_base + src_off * be, be, gpu::kHostToDevice, ms), "non-uva paged mat_host v");
                            bck(gpu::memcpy_async(stage_sk_dev + dst_off * B, sk_base + src_off * B, static_cast<size_t>(B) * sizeof(float), gpu::kHostToDevice, ms), "non-uva paged mat_host sk");
                            bck(gpu::memcpy_async(stage_sv_dev + dst_off * B, sv_base + src_off * B, static_cast<size_t>(B) * sizeof(float), gpu::kHostToDevice, ms), "non-uva paged mat_host sv");
                        }
                    }
                } else {
                    for (int32_t h = 0; h < H; ++h) {
                        const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk);
                        const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(nb);
                        bck(gpu::memcpy_async(stage_k_dev + dst_off * be, hk_base + src_off * be,
                                              static_cast<size_t>(nb) * be, gpu::kHostToDevice, ms), "non-uva mat_host k");
                        bck(gpu::memcpy_async(stage_v_dev + dst_off * be, hv_base + src_off * be,
                                              static_cast<size_t>(nb) * be, gpu::kHostToDevice, ms), "non-uva mat_host v");
                        bck(gpu::memcpy_async(stage_sk_dev + dst_off * B, sk_base + src_off * B,
                                              static_cast<size_t>(nb) * B * sizeof(float), gpu::kHostToDevice, ms), "non-uva mat_host sk");
                        bck(gpu::memcpy_async(stage_sv_dev + dst_off * B, sv_base + src_off * B,
                                              static_cast<size_t>(nb) * B * sizeof(float), gpu::kHostToDevice, ms), "non-uva mat_host sv");
                    }
                }
                const int32_t tr0 = std::max(row0, blk * B);
                const int32_t tr1 = std::min(row_end, (blk + nb) * B);
                const int32_t tc  = tr1 - tr0;
                const int32_t local_row0  = tr0 - blk * B;
                const int64_t dst_row_off = static_cast<int64_t>(tr0 - row0) * H * D;
                launch_materialize(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                                   nullptr, nullptr,
                                   dst_k_f16 + dst_row_off, dst_v_f16 + dst_row_off,
                                   nullptr,
                                   nb, local_row0, tc, nb * B, 0, ms);
                bck(gpu::stream_synchronize(ms), "non-uva mat_host sync");
            }
        }
    }
};

bool basinkv_gpu_available() noexcept { return true; }

BasinKvPool::BasinKvPool() : impl_(std::make_unique<Impl>()) {}
BasinKvPool::~BasinKvPool() {
    try { destroy(); } catch (...) {}
}

void BasinKvPool::init(const BasinKvConfig& cfg) {
    destroy();
    basinkv_validate_config(cfg);
    ScopedDevice dev(cfg.device_id);

    impl_->cfg = cfg;
    const int32_t S  = cfg.n_seqs;
    const int32_t L  = cfg.n_layers;
    const size_t  total_slots = static_cast<size_t>(S) * static_cast<size_t>(L);
    const int32_t Hq = cfg.n_head_q;
    const int32_t Hk = cfg.n_head_kv;
    const int32_t D  = cfg.head_dim;
    const int32_t B  = cfg.block_size;
    const int32_t W  = cfg.resident_blocks();
    const int32_t M  = cfg.max_blocks();
    // Size transfer-plan and non-UVA staging buffers for kMaxTransferCap so cap_override up to 64
    // (e.g. post-prefill priming when cfg.transfer_cap < 64) never overflows in UVA or staged modes.
    const int32_t plan_cap = std::max<int32_t>(cfg.transfer_cap, kMaxTransferCap);
    const int32_t hd = cfg.host_kv_dim();

    // Apple Silicon uses unified memory (MTLResourceStorageModeShared), so zero-copy UVA is native
    // unless explicitly disabled via cfg.disable_uva.
    impl_->use_uva  = !cfg.disable_uva;
    impl_->is_paged = cfg.is_paged();
    impl_->pool_cap = impl_->is_paged ? basinkv_resolve_pool_blocks(cfg) : 0;

    try {
        bck(gpu::malloc_device(&impl_->shared_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "shared_scores");

        if (cfg.index_mode == BasinIndexMode::kSphereInt4 || cfg.host_quant == BasinHostQuant::kWhtInt4) {
            basinkv_generate_wht_signs(D, cfg.wht_seed, impl_->h_wht_signs);
            bck(gpu::malloc_device(&impl_->d_wht_signs, static_cast<size_t>(D) * sizeof(float)), "d_wht_signs");
            bck(gpu::memcpy_sync(impl_->d_wht_signs, impl_->h_wht_signs.data(), static_cast<size_t>(D) * sizeof(float),
                                 gpu::kHostToDevice), "upload d_wht_signs");
        }

        if (impl_->is_paged) {
            const size_t P = static_cast<size_t>(impl_->pool_cap);
            const size_t pool_kv_bytes = P * static_cast<size_t>(Hk) * static_cast<size_t>(B) * static_cast<size_t>(hd);
            const size_t pool_sc_bytes = P * static_cast<size_t>(Hk) * static_cast<size_t>(B) * sizeof(float);
            if (impl_->use_uva) {
                const unsigned flags = gpu::kHostAllocMapped | gpu::kHostAllocPortable;
                gpu::Error ek  = gpu::host_alloc(&impl_->pool_host_k_i8, pool_kv_bytes, flags);
                gpu::Error ev  = (ek  == gpu::kSuccess) ? gpu::host_alloc(&impl_->pool_host_v_i8, pool_kv_bytes, flags) : ek;
                gpu::Error esk = (ev  == gpu::kSuccess) ? gpu::host_alloc(&impl_->pool_host_k_scale, pool_sc_bytes, flags) : ev;
                gpu::Error esv = (esk == gpu::kSuccess) ? gpu::host_alloc(&impl_->pool_host_v_scale, pool_sc_bytes, flags) : esk;
                if (esv == gpu::kSuccess) {
                    void *pk = nullptr, *pv = nullptr, *psk = nullptr, *psv = nullptr;
                    ek  = gpu::host_device_pointer_raw(&pk, impl_->pool_host_k_i8);
                    ev  = (ek  == gpu::kSuccess) ? gpu::host_device_pointer_raw(&pv, impl_->pool_host_v_i8) : ek;
                    esk = (ev  == gpu::kSuccess) ? gpu::host_device_pointer_raw(&psk, impl_->pool_host_k_scale) : ev;
                    esv = (esk == gpu::kSuccess) ? gpu::host_device_pointer_raw(&psv, impl_->pool_host_v_scale) : esk;
                    if (esv == gpu::kSuccess) {
                        impl_->pool_dev_k_i8 = static_cast<int8_t*>(pk);
                        impl_->pool_dev_v_i8 = static_cast<int8_t*>(pv);
                        impl_->pool_dev_sk   = static_cast<float*>(psk);
                        impl_->pool_dev_sv   = static_cast<float*>(psv);
                    }
                }
                if (esv != gpu::kSuccess) {
                    gpu::get_last_error();
                    if (impl_->pool_host_k_i8) { gpu::free_host(impl_->pool_host_k_i8); impl_->pool_host_k_i8 = nullptr; }
                    if (impl_->pool_host_v_i8) { gpu::free_host(impl_->pool_host_v_i8); impl_->pool_host_v_i8 = nullptr; }
                    if (impl_->pool_host_k_scale) { gpu::free_host(impl_->pool_host_k_scale); impl_->pool_host_k_scale = nullptr; }
                    if (impl_->pool_host_v_scale) { gpu::free_host(impl_->pool_host_v_scale); impl_->pool_host_v_scale = nullptr; }
                    impl_->pool_dev_k_i8 = impl_->pool_dev_v_i8 = nullptr;
                    impl_->pool_dev_sk = impl_->pool_dev_sv = nullptr;
                    impl_->use_uva = false;
                }
            }
            if (!impl_->pool_host_k_i8) {
                bck(gpu::malloc_host(&impl_->pool_host_k_i8, pool_kv_bytes), "pool_host_k_i8");
                bck(gpu::malloc_host(&impl_->pool_host_v_i8, pool_kv_bytes), "pool_host_v_i8");
                bck(gpu::malloc_host(&impl_->pool_host_k_scale, pool_sc_bytes), "pool_host_k_scale");
                bck(gpu::malloc_host(&impl_->pool_host_v_scale, pool_sc_bytes), "pool_host_v_scale");
            }

            bck(gpu::malloc_device(&impl_->d_free_stack, P * sizeof(int32_t)), "d_free_stack");
            bck(gpu::malloc_device(&impl_->d_free_top, sizeof(int32_t)), "d_free_top");
            bck(gpu::malloc_device(&impl_->d_refcount, P * sizeof(int32_t)), "d_refcount");
            bck(gpu::malloc_device(&impl_->d_pool_oom, sizeof(int32_t)), "d_pool_oom");

            impl_->h_free_stack = static_cast<int32_t*>(gpu::host_view(impl_->d_free_stack));
            impl_->h_free_top   = static_cast<int32_t*>(gpu::host_view(impl_->d_free_top));
            impl_->h_refcount   = static_cast<int32_t*>(gpu::host_view(impl_->d_refcount));
            impl_->h_pool_oom   = static_cast<int32_t*>(gpu::host_view(impl_->d_pool_oom));
            if (!impl_->h_free_stack || !impl_->h_free_top || !impl_->h_refcount || !impl_->h_pool_oom)
                throw std::runtime_error("BasinKV: failed to obtain Metal host_view for paged pool metadata");

            for (int32_t i = 0; i < impl_->pool_cap; ++i) {
                impl_->h_free_stack[i] = impl_->pool_cap - 1 - i;
                impl_->h_refcount[i]   = 0;
            }
            *impl_->h_free_top = impl_->pool_cap;
            *impl_->h_pool_oom = 0;
            impl_->pool_gpu_dirty = false;
            impl_->approx_free_blocks = impl_->pool_cap;
        }

        impl_->layers.resize(total_slots);
        const bool   is_q8_hot     = cfg.hot_is_q8();
        const size_t hot_bytes     = static_cast<size_t>(W) * B * Hk * D * sizeof(uint16_t);
        const size_t hot_q8_bytes  = static_cast<size_t>(W) * B * Hk * D * sizeof(int8_t);
        const size_t hot_sc_bytes  = static_cast<size_t>(W) * B * Hk * (D / 32) * sizeof(uint16_t);
        const size_t host_kv_bytes = static_cast<size_t>(Hk) * M * B * static_cast<size_t>(hd);
        const size_t host_sc_bytes = static_cast<size_t>(Hk) * M * B * sizeof(float);

        for (size_t slot = 0; slot < total_slots; ++slot) {
            LayerState& st = impl_->layers[slot];
            if (is_q8_hot) {
                bck(gpu::malloc_device(&st.hot_k_q8, hot_q8_bytes), "hot_k_q8");
                bck(gpu::malloc_device(&st.hot_v_q8, hot_q8_bytes), "hot_v_q8");
                bck(gpu::malloc_device(&st.hot_k_scale, hot_sc_bytes), "hot_k_scale");
                bck(gpu::malloc_device(&st.hot_v_scale, hot_sc_bytes), "hot_v_scale");
                bck(gpu::memset_device(st.hot_k_q8, 0, hot_q8_bytes), "zero hot_k_q8");
                bck(gpu::memset_device(st.hot_v_q8, 0, hot_q8_bytes), "zero hot_v_q8");
                bck(gpu::memset_device(st.hot_k_scale, 0, hot_sc_bytes), "zero hot_k_scale");
                bck(gpu::memset_device(st.hot_v_scale, 0, hot_sc_bytes), "zero hot_v_scale");
            } else {
                bck(gpu::malloc_device(&st.hot_k, hot_bytes), "hot_k");
                bck(gpu::malloc_device(&st.hot_v, hot_bytes), "hot_v");
                bck(gpu::memset_device(st.hot_k, 0, hot_bytes), "zero hot_k");
                bck(gpu::memset_device(st.hot_v, 0, hot_bytes), "zero hot_v");
            }

            if (impl_->is_paged) {
                bck(gpu::malloc_device(&st.d_block_table, static_cast<size_t>(M) * sizeof(int32_t)), "d_block_table");
                st.h_block_table = static_cast<int32_t*>(gpu::host_view(st.d_block_table));
                if (!st.h_block_table)
                    throw std::runtime_error("BasinKV: failed to obtain Metal host_view for d_block_table");
                std::fill_n(st.h_block_table, static_cast<size_t>(M), -1);
            } else {
                if (impl_->use_uva) {
                    const unsigned flags = gpu::kHostAllocMapped | gpu::kHostAllocPortable;
                    gpu::Error ek  = gpu::host_alloc(&st.host_k_i8, host_kv_bytes, flags);
                    gpu::Error ev  = (ek  == gpu::kSuccess) ? gpu::host_alloc(&st.host_v_i8, host_kv_bytes, flags) : ek;
                    gpu::Error esk = (ev  == gpu::kSuccess) ? gpu::host_alloc(&st.host_k_scale, host_sc_bytes, flags) : ev;
                    gpu::Error esv = (esk == gpu::kSuccess) ? gpu::host_alloc(&st.host_v_scale, host_sc_bytes, flags) : esk;
                    if (esv == gpu::kSuccess) {
                        void *pk = nullptr, *pv = nullptr, *psk = nullptr, *psv = nullptr;
                        ek  = gpu::host_device_pointer_raw(&pk, st.host_k_i8);
                        ev  = (ek  == gpu::kSuccess) ? gpu::host_device_pointer_raw(&pv, st.host_v_i8) : ek;
                        esk = (ev  == gpu::kSuccess) ? gpu::host_device_pointer_raw(&psk, st.host_k_scale) : ev;
                        esv = (esk == gpu::kSuccess) ? gpu::host_device_pointer_raw(&psv, st.host_v_scale) : esk;
                        if (esv == gpu::kSuccess) {
                            st.dev_host_k_i8 = static_cast<int8_t*>(pk);
                            st.dev_host_v_i8 = static_cast<int8_t*>(pv);
                            st.dev_host_sk   = static_cast<float*>(psk);
                            st.dev_host_sv   = static_cast<float*>(psv);
                        }
                    }
                    if (esv != gpu::kSuccess) {
                        gpu::get_last_error();
                        if (st.host_k_i8) { gpu::free_host(st.host_k_i8); st.host_k_i8 = nullptr; }
                        if (st.host_v_i8) { gpu::free_host(st.host_v_i8); st.host_v_i8 = nullptr; }
                        if (st.host_k_scale) { gpu::free_host(st.host_k_scale); st.host_k_scale = nullptr; }
                        if (st.host_v_scale) { gpu::free_host(st.host_v_scale); st.host_v_scale = nullptr; }
                        st.dev_host_k_i8 = st.dev_host_v_i8 = nullptr;
                        st.dev_host_sk = st.dev_host_sv = nullptr;
                        impl_->use_uva = false;
                    }
                }
                if (!st.host_k_i8) {
                    bck(gpu::malloc_host(&st.host_k_i8, host_kv_bytes), "host_k_i8");
                    bck(gpu::malloc_host(&st.host_v_i8, host_kv_bytes), "host_v_i8");
                    bck(gpu::malloc_host(&st.host_k_scale, host_sc_bytes), "host_k_scale");
                    bck(gpu::malloc_host(&st.host_v_scale, host_sc_bytes), "host_v_scale");
                }
            }

            // Block summary index: kept only for layers that seal and score with it (slot % L).
            // Layers below `summary_first_layer` are scored externally (--basinkv-qsa trunk) and never read it.
            const int32_t layer_idx = static_cast<int32_t>(slot % static_cast<size_t>(L));
            if (cfg.layer_has_summary(layer_idx)) {
                if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
                    bck(gpu::malloc_device(&st.sphere_packed, static_cast<size_t>(Hk) * M * (D / 2)), "sphere_packed");
                    bck(gpu::malloc_device(&st.sphere_scale,  static_cast<size_t>(Hk) * M * sizeof(float)), "sphere_scale");
                    bck(gpu::malloc_device(&st.sphere_radii,  static_cast<size_t>(Hk) * M * 2 * sizeof(uint16_t)), "sphere_radii");
                } else {
                    bck(gpu::malloc_device(&st.idx_k_min,  static_cast<size_t>(Hk) * M * D), "idx_k_min");
                    bck(gpu::malloc_device(&st.idx_k_max,  static_cast<size_t>(Hk) * M * D), "idx_k_max");
                    bck(gpu::malloc_device(&st.idx_smin,   static_cast<size_t>(Hk) * M * sizeof(float)), "idx_smin");
                    bck(gpu::malloc_device(&st.idx_smax,   static_cast<size_t>(Hk) * M * sizeof(float)), "idx_smax");
                    bck(gpu::malloc_device(&st.tail_k_min, static_cast<size_t>(Hk) * D * sizeof(float)), "tail_k_min");
                    bck(gpu::malloc_device(&st.tail_k_max, static_cast<size_t>(Hk) * D * sizeof(float)), "tail_k_max");
                }
            }

            bck(gpu::malloc_device(&st.d_scalars, sizeof(BasinDevScalars)), "d_scalars");
            st.h_scalars = static_cast<BasinDevScalars*>(gpu::host_view(st.d_scalars));
            if (!st.h_scalars)
                throw std::runtime_error("BasinKV: failed to obtain Metal host_view for d_scalars");
            *st.h_scalars = BasinDevScalars{};

            bck(gpu::malloc_device(&st.gpu_to_cpu,         static_cast<size_t>(Hk) * W * sizeof(int32_t)), "gpu_to_cpu");
            bck(gpu::malloc_device(&st.cpu_to_gpu,         static_cast<size_t>(Hk) * M * sizeof(int32_t)), "cpu_to_gpu");
            bck(gpu::malloc_device(&st.last_selected_step, static_cast<size_t>(Hk) * W * sizeof(int64_t)), "last_selected_step");
            bck(gpu::malloc_device(&st.src_cpu_blocks,     static_cast<size_t>(Hk) * static_cast<size_t>(plan_cap) * sizeof(int32_t)), "src_cpu_blocks");
            bck(gpu::malloc_device(&st.dst_gpu_slots,      static_cast<size_t>(Hk) * static_cast<size_t>(plan_cap) * sizeof(int32_t)), "dst_gpu_slots");
            bck(gpu::malloc_device(&st.admit_valid,        static_cast<size_t>(Hk) * static_cast<size_t>(plan_cap) * sizeof(uint8_t)), "admit_valid");
            bck(gpu::malloc_device(&st.admitted_counter,   sizeof(uint64_t)), "admitted_counter");
            bck(gpu::malloc_device(&st.q_staging,          static_cast<size_t>(Hq) * D * sizeof(float)), "q_staging");
            if (cfg.external_scores) {
                bck(gpu::malloc_device(&st.ext_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "ext_scores");
            }
        }

        if (!impl_->use_uva) {
            impl_->stage_cap_blks = std::max<int32_t>(Hk * plan_cap, Hk * std::min<int32_t>(kPrefillTile, M));
            const size_t cap = static_cast<size_t>(impl_->stage_cap_blks);
            bck(gpu::malloc_device(&impl_->stage_k_dev,  cap * B * static_cast<size_t>(hd)), "stage_k_dev");
            bck(gpu::malloc_device(&impl_->stage_v_dev,  cap * B * static_cast<size_t>(hd)), "stage_v_dev");
            bck(gpu::malloc_device(&impl_->stage_sk_dev, cap * B * sizeof(float)), "stage_sk_dev");
            bck(gpu::malloc_device(&impl_->stage_sv_dev, cap * B * sizeof(float)), "stage_sv_dev");
            bck(gpu::malloc_device(&impl_->stage_h_dev,  cap * sizeof(int32_t)), "stage_h_dev");
            bck(gpu::malloc_device(&impl_->stage_s_dev,  cap * sizeof(int32_t)), "stage_s_dev");
        }

        impl_->initialized = true;
        reset_all(nullptr);
        bck(gpu::device_synchronize(), "BasinKV init sync");
    } catch (...) {
        destroy();
        throw;
    }
}

void BasinKvPool::destroy() {
    if (!impl_) return;
    if (impl_->initialized) (void) gpu::device_synchronize();
    for (auto& st : impl_->layers) {
        if (st.hot_k) gpu::free_device(st.hot_k);
        if (st.hot_v) gpu::free_device(st.hot_v);
        if (st.hot_k_q8) gpu::free_device(st.hot_k_q8);
        if (st.hot_v_q8) gpu::free_device(st.hot_v_q8);
        if (st.hot_k_scale) gpu::free_device(st.hot_k_scale);
        if (st.hot_v_scale) gpu::free_device(st.hot_v_scale);
        if (st.host_k_i8) gpu::free_host(st.host_k_i8);
        if (st.host_v_i8) gpu::free_host(st.host_v_i8);
        if (st.host_k_scale) gpu::free_host(st.host_k_scale);
        if (st.host_v_scale) gpu::free_host(st.host_v_scale);
        if (st.idx_k_min) gpu::free_device(st.idx_k_min);
        if (st.idx_k_max) gpu::free_device(st.idx_k_max);
        if (st.idx_smin) gpu::free_device(st.idx_smin);
        if (st.idx_smax) gpu::free_device(st.idx_smax);
        if (st.tail_k_min) gpu::free_device(st.tail_k_min);
        if (st.tail_k_max) gpu::free_device(st.tail_k_max);
        if (st.sphere_packed) gpu::free_device(st.sphere_packed);
        if (st.sphere_scale) gpu::free_device(st.sphere_scale);
        if (st.sphere_radii) gpu::free_device(st.sphere_radii);
        if (st.d_scalars) gpu::free_device(st.d_scalars);
        if (st.d_block_table) gpu::free_device(st.d_block_table);
        if (st.gpu_to_cpu) gpu::free_device(st.gpu_to_cpu);
        if (st.cpu_to_gpu) gpu::free_device(st.cpu_to_gpu);
        if (st.last_selected_step) gpu::free_device(st.last_selected_step);
        if (st.src_cpu_blocks) gpu::free_device(st.src_cpu_blocks);
        if (st.dst_gpu_slots) gpu::free_device(st.dst_gpu_slots);
        if (st.admit_valid) gpu::free_device(st.admit_valid);
        if (st.admitted_counter) gpu::free_device(st.admitted_counter);
        if (st.q_staging) gpu::free_device(st.q_staging);
        if (st.ext_scores) gpu::free_device(st.ext_scores);
    }
    impl_->layers.clear();
    impl_->prefix_snapshots.clear();
    impl_->next_prefix_id = 0;
    impl_->prefix_lru_clock = 0;
    if (impl_->d_free_stack) { gpu::free_device(impl_->d_free_stack); impl_->d_free_stack = nullptr; impl_->h_free_stack = nullptr; }
    if (impl_->d_free_top)   { gpu::free_device(impl_->d_free_top);   impl_->d_free_top   = nullptr; impl_->h_free_top   = nullptr; }
    if (impl_->d_refcount)   { gpu::free_device(impl_->d_refcount);   impl_->d_refcount   = nullptr; impl_->h_refcount   = nullptr; }
    if (impl_->d_pool_oom)   { gpu::free_device(impl_->d_pool_oom);   impl_->d_pool_oom   = nullptr; impl_->h_pool_oom   = nullptr; }
    if (impl_->pool_host_k_i8)    { gpu::free_host(impl_->pool_host_k_i8);    impl_->pool_host_k_i8    = nullptr; }
    if (impl_->pool_host_v_i8)    { gpu::free_host(impl_->pool_host_v_i8);    impl_->pool_host_v_i8    = nullptr; }
    if (impl_->pool_host_k_scale) { gpu::free_host(impl_->pool_host_k_scale); impl_->pool_host_k_scale = nullptr; }
    if (impl_->pool_host_v_scale) { gpu::free_host(impl_->pool_host_v_scale); impl_->pool_host_v_scale = nullptr; }
    impl_->pool_dev_k_i8 = impl_->pool_dev_v_i8 = nullptr;
    impl_->pool_dev_sk   = impl_->pool_dev_sv   = nullptr;
    impl_->is_paged = false;
    impl_->pool_cap = 0;
    impl_->pool_gpu_dirty = false;
    impl_->approx_free_blocks = 0;
    if (impl_->stage_k_dev)  { gpu::free_device(impl_->stage_k_dev);  impl_->stage_k_dev = nullptr; }
    if (impl_->stage_v_dev)  { gpu::free_device(impl_->stage_v_dev);  impl_->stage_v_dev = nullptr; }
    if (impl_->stage_sk_dev) { gpu::free_device(impl_->stage_sk_dev); impl_->stage_sk_dev = nullptr; }
    if (impl_->stage_sv_dev) { gpu::free_device(impl_->stage_sv_dev); impl_->stage_sv_dev = nullptr; }
    if (impl_->stage_h_dev)  { gpu::free_device(impl_->stage_h_dev);  impl_->stage_h_dev = nullptr; }
    if (impl_->stage_s_dev)  { gpu::free_device(impl_->stage_s_dev);  impl_->stage_s_dev = nullptr; }
    if (impl_->shared_scores) { gpu::free_device(impl_->shared_scores); impl_->shared_scores = nullptr; }
    if (impl_->d_wht_signs)   { gpu::free_device(impl_->d_wht_signs);   impl_->d_wht_signs = nullptr; }
    impl_->h_wht_signs.clear();
    impl_->initialized = false;
    impl_->use_uva = false;
}

bool BasinKvPool::is_initialized() const noexcept { return impl_ && impl_->initialized; }
bool BasinKvPool::is_using_uva() const noexcept { return impl_ && impl_->use_uva; }
bool BasinKvPool::is_paged() const noexcept { return impl_ && impl_->is_paged; }
int32_t BasinKvPool::pool_capacity_blocks() const noexcept { return impl_ ? impl_->pool_cap : 0; }
int32_t BasinKvPool::pool_free_blocks(void* main_stream) {
    if (!impl_ || !impl_->initialized || !impl_->is_paged) return 0;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_pool_if_dirty(to_stream(main_stream), /*throw_on_oom=*/false);
    return *impl_->h_free_top;
}
const BasinKvConfig& BasinKvPool::config() const noexcept { return impl_->cfg; }
BasinKvFootprint BasinKvPool::footprint() const noexcept { return basinkv_estimate_footprint(impl_->cfg); }

BasinHotQuant BasinKvPool::hot_quant() const noexcept {
    return impl_ ? impl_->cfg.hot_quant : BasinHotQuant::kF16;
}

uint16_t* BasinKvPool::hot_k_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].hot_k;
}
uint16_t* BasinKvPool::hot_k(int32_t layer) const noexcept { return hot_k_seq(0, layer); }

uint16_t* BasinKvPool::hot_v_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].hot_v;
}
uint16_t* BasinKvPool::hot_v(int32_t layer) const noexcept { return hot_v_seq(0, layer); }

int8_t* BasinKvPool::hot_k_q8_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].hot_k_q8;
}
int8_t* BasinKvPool::hot_k_q8(int32_t layer) const noexcept { return hot_k_q8_seq(0, layer); }

int8_t* BasinKvPool::hot_v_q8_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].hot_v_q8;
}
int8_t* BasinKvPool::hot_v_q8(int32_t layer) const noexcept { return hot_v_q8_seq(0, layer); }

uint16_t* BasinKvPool::hot_k_scale_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].hot_k_scale;
}
uint16_t* BasinKvPool::hot_k_scale(int32_t layer) const noexcept { return hot_k_scale_seq(0, layer); }

uint16_t* BasinKvPool::hot_v_scale_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].hot_v_scale;
}
uint16_t* BasinKvPool::hot_v_scale(int32_t layer) const noexcept { return hot_v_scale_seq(0, layer); }

const long long* BasinKvPool::d_eff_pos_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].d_eff_pos_ptr();
}
const long long* BasinKvPool::d_eff_pos(int32_t layer) const noexcept { return d_eff_pos_seq(0, layer); }

float* BasinKvPool::external_scores_buffer_seq(int32_t seq, int32_t layer) const noexcept {
    if (!impl_ || !impl_->initialized || seq < 0 || seq >= impl_->cfg.n_seqs ||
        layer < 0 || layer >= impl_->cfg.n_layers)
        return nullptr;
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) +
                       static_cast<size_t>(layer);
    return impl_->layers[idx].ext_scores;
}
float* BasinKvPool::external_scores_buffer(int32_t layer) const noexcept {
    return external_scores_buffer_seq(0, layer);
}

int64_t BasinKvPool::effective_pos(int64_t pos) const noexcept {
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int64_t res = static_cast<int64_t>(W) * B;
    return (pos < res) ? pos : (static_cast<int64_t>(W - 1) * B + (pos % B));
}

int32_t BasinKvPool::seq_len_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].seq_len;
}
int32_t BasinKvPool::seq_len(int32_t layer) const noexcept { return seq_len_seq(0, layer); }

int32_t BasinKvPool::resident_tokens() const noexcept { return impl_->cfg.resident_tokens(); }

void BasinKvPool::wait_layer_ready_seq(int32_t seq, int32_t layer, void*) {
    (void) impl_->slot_index(seq, layer);
    // Lookahead runs stream-ordered on main_stream on Metal UMA -> zero cross-stream wait needed.
}
void BasinKvPool::wait_layer_ready(int32_t layer, void* main_stream) { wait_layer_ready_seq(0, layer, main_stream); }

void BasinKvPool::join_all_pending(void*) {
    // Stream-ordered on main_stream.
}

void BasinKvPool::join_bg_in_capture(void*) {
    // Stream-ordered on main_stream inside Metal graph capture.
}

void BasinKvPool::mark_device_state_dirty() noexcept {
    if (!impl_) return;
    for (auto& st : impl_->layers) st.device_state_dirty = true;
    if (impl_->is_paged) {
        impl_->pool_gpu_dirty = true;
        const int32_t dec = impl_->cfg.n_seqs * impl_->cfg.n_layers;
        impl_->approx_free_blocks = std::max<int32_t>(0, impl_->approx_free_blocks - dec);
    }
}

void BasinKvPool::mark_seq_dirty(int32_t seq) noexcept {
    if (!impl_ || !impl_->initialized) return;
    if (seq < 0 || seq >= impl_->cfg.n_seqs) return;
    const size_t base = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers);
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l)
        impl_->layers[base + static_cast<size_t>(l)].device_state_dirty = true;
    if (impl_->is_paged) {
        impl_->pool_gpu_dirty = true;
        impl_->approx_free_blocks = std::max<int32_t>(0, impl_->approx_free_blocks - impl_->cfg.n_layers);
    }
}

void BasinKvPool::check_pool_oom(void* main_stream) {
    if (!impl_ || !impl_->initialized || !impl_->is_paged) return;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_pool_if_dirty(to_stream(main_stream), /*throw_on_oom=*/true);
}

void BasinKvPool::ensure_decode_headroom(const int32_t* seqs, int32_t n_seqs, int32_t tokens_per_seq,
                                         void* main_stream, bool allow_sync) {
    if (!impl_ || !impl_->initialized || !impl_->is_paged) return;
    if (n_seqs <= 0) return;
    (void) seqs;
    const int32_t B = impl_->cfg.block_size;
    const int32_t L = impl_->cfg.n_layers;
    const int32_t boundary_crossings = (std::max<int32_t>(1, tokens_per_seq) + B - 1) / B;
    const int32_t need = n_seqs * L * boundary_crossings;

    if (!allow_sync) {
        // Inside an active Metal chunked doorbell pass: NEVER synchronize the stream!
        // Only run Tier-1 LRU prefix eviction if pool is not GPU-dirty and headroom is low.
        if (!impl_->pool_gpu_dirty && impl_->h_free_top) {
            while (*impl_->h_free_top < need) {
                if (!impl_->evict_lru_prefix_cow_synced()) break;
            }
            impl_->approx_free_blocks = *impl_->h_free_top;
        }
        return;
    }

    // Fast non-syncing path when conservative lower bound guarantees plenty of headroom
    if (impl_->approx_free_blocks >= need && (!impl_->h_pool_oom || *impl_->h_pool_oom == 0)) {
        return;
    }

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);
    while (*impl_->h_free_top < need) {
        if (!impl_->evict_lru_prefix_cow_synced()) {
            throw BasinKvPoolExhausted(
                "BasinKV paged cold pool exhausted before decode: need " + std::to_string(need) +
                " blocks for " + std::to_string(n_seqs) + " active seq(s), free=" +
                std::to_string(*impl_->h_free_top) + ", cap=" + std::to_string(impl_->pool_cap));
        }
    }
    impl_->approx_free_blocks = *impl_->h_free_top;
}

void BasinKvPool::sync_host_state(void* main_stream) {
    if (!impl_->initialized) return;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_all_if_dirty(to_stream(main_stream));
}

void BasinKvPool::sync_background() {
    if (!impl_->initialized) return;
    ScopedDevice dev(impl_->cfg.device_id);
    bck(gpu::device_synchronize(), "sync_background");
}

void BasinKvPool::reset_layer_seq(int32_t seq, int32_t layer, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int32_t D = impl_->cfg.head_dim;

    const int64_t g2c_n = static_cast<int64_t>(H) * W;
    const int64_t c2g_n = static_cast<int64_t>(H) * M;
    if (impl_->is_paged) {
        impl_->release_block_table_range(st, 0, M, ms);
    }
    dispatch_fill_i32(st.gpu_to_cpu, g2c_n, -1, ms);
    dispatch_fill_i32(st.cpu_to_gpu, c2g_n, -1, ms);
    bck(gpu::memset_async(st.last_selected_step, 0, static_cast<size_t>(g2c_n) * sizeof(int64_t), ms), "reset lrs");
    bck(gpu::memset_async(st.admitted_counter, 0, sizeof(uint64_t), ms), "reset admitted");
    if (st.tail_k_min) {
        bck(gpu::memset_async(st.tail_k_min, 0, static_cast<size_t>(H) * D * sizeof(float), ms), "reset tail_min");
        bck(gpu::memset_async(st.tail_k_max, 0, static_cast<size_t>(H) * D * sizeof(float), ms), "reset tail_max");
    }
    if (impl_->cfg.hot_is_q8()) {
        const size_t q8_bytes = static_cast<size_t>(W) * B * H * D;
        const size_t sc_bytes = static_cast<size_t>(W) * B * H * (D / 32) * sizeof(uint16_t);
        bck(gpu::memset_async(st.hot_k_q8, 0, q8_bytes, ms), "reset hot_k_q8");
        bck(gpu::memset_async(st.hot_v_q8, 0, q8_bytes, ms), "reset hot_v_q8");
        bck(gpu::memset_async(st.hot_k_scale, 0, sc_bytes, ms), "reset hot_k_scale");
        bck(gpu::memset_async(st.hot_v_scale, 0, sc_bytes, ms), "reset hot_v_scale");
    } else {
        bck(gpu::memset_async(st.hot_k, 0, static_cast<size_t>(W) * B * H * D * sizeof(uint16_t), ms), "reset hot_k");
        bck(gpu::memset_async(st.hot_v, 0, static_cast<size_t>(W) * B * H * D * sizeof(uint16_t), ms), "reset hot_v");
    }
    dispatch_set_scalars(st.d_scalars, 0, 0, 0, ms);

    st.seq_len = 0;
    st.flushed_blks = 0;
    st.host_valid_rows = 0;
    st.step = 0;
    st.device_state_dirty = false;
}
void BasinKvPool::reset_layer(int32_t layer, void* main_stream) { reset_layer_seq(0, layer, main_stream); }

void BasinKvPool::reset_seq(int32_t seq, void* main_stream) {
    impl_->validate_seq(seq);
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) reset_layer_seq(seq, l, main_stream);
}

void BasinKvPool::reset_all(void* main_stream) {
    if (!impl_->initialized) return;
    for (int32_t s = 0; s < impl_->cfg.n_seqs; ++s) reset_seq(s, main_stream);
}

void BasinKvPool::truncate_layer_seq(int32_t seq, int32_t layer, int32_t new_seq_len, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(slot, ms);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    impl_->ensure_completed_tail_flushed(st, ms);

    if (new_seq_len <= 0) {
        reset_layer_seq(seq, layer, main_stream);
        return;
    }
    if (new_seq_len >= st.seq_len) return;

    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t row_elems = H * D;
    const int32_t new_full_blks = new_seq_len / B;
    const int32_t new_open      = new_seq_len % B;
    const int32_t old_full_blks = st.flushed_blks;

    // Fast path A: lossless short-context rollback (st.seq_len <= W * B)
    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (st.seq_len <= W * B) {
        if (new_open > 0) {
            if (is_q8_hot) {
                dispatch_zero_q8_rows(st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                      static_cast<int64_t>(new_full_blks) * B + new_open,
                                      B - new_open, row_elems, ms);
            } else {
                dispatch_zero_f16_rows(st.hot_k, st.hot_v,
                                       static_cast<int64_t>(new_full_blks) * B + new_open,
                                       B - new_open, row_elems, ms);
            }
        }
        const int32_t n_blks = (new_seq_len + B - 1) / B;
        std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
        std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
        std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t b = 0; b < n_blks; ++b) {
                g2c[static_cast<size_t>(h) * W + b] = b;
                c2g[static_cast<size_t>(h) * M + b] = b;
            }
        }
        bck(gpu::memcpy_async(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), gpu::kHostToDevice, ms), "trunc short g2c");
        bck(gpu::memcpy_async(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), gpu::kHostToDevice, ms), "trunc short c2g");
        bck(gpu::memcpy_async(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), gpu::kHostToDevice, ms), "trunc short lrs");
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (new_seq_len - 1) / B;
            const int32_t valid_in_last = new_open > 0 ? new_open : B;
            if (is_q8_hot) {
                dispatch_recompute_tail_extrema_q8(st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max,
                                                   H, B, D, last_blk, valid_in_last, ms);
            } else {
                dispatch_recompute_tail_extrema(st.hot_k, st.tail_k_min, st.tail_k_max,
                                                H, B, D, last_blk, valid_in_last, ms);
            }
        }
        st.seq_len = new_seq_len;
        st.flushed_blks = new_full_blks;
        if (impl_->is_paged) {
            impl_->release_block_table_range(st, new_full_blks, M, ms);
            st.host_valid_rows = new_full_blks * B;
        } else {
            st.host_valid_rows = std::max(new_full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        }
        dispatch_set_scalars(st.d_scalars, st.seq_len, st.step,
                             static_cast<long long>(new_seq_len - 1), ms);
        return;
    }

    // Fast path B: long-context intra-tail rollback (same open block)
    if (new_seq_len > W * B && new_full_blks == old_full_blks && new_open > 0) {
        const int32_t tslot = impl_->cfg.tail_slot();
        if (is_q8_hot) {
            dispatch_zero_q8_rows(st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                  static_cast<int64_t>(tslot) * B + new_open,
                                  B - new_open, row_elems, ms);
        } else {
            dispatch_zero_f16_rows(st.hot_k, st.hot_v,
                                   static_cast<int64_t>(tslot) * B + new_open,
                                   B - new_open, row_elems, ms);
        }
        if (st.tail_k_min != nullptr) {
            if (is_q8_hot) {
                dispatch_recompute_tail_extrema_q8(st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max,
                                                   H, B, D, tslot, new_open, ms);
            } else {
                dispatch_recompute_tail_extrema(st.hot_k, st.tail_k_min, st.tail_k_max,
                                                H, B, D, tslot, new_open, ms);
            }
        }
        st.seq_len = new_seq_len;
        if (impl_->is_paged) {
            impl_->release_block_table_range(st, new_full_blks, M, ms);
            st.host_valid_rows = new_full_blks * B;
        } else {
            st.host_valid_rows = std::max(new_full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        }
        const long long eff = static_cast<long long>(W - 1) * B + (new_open - 1);
        dispatch_set_scalars(st.d_scalars, st.seq_len, st.step, eff, ms);
        return;
    }

    int32_t tail_from_slot = -1;
    if (new_open > 0) {
        if (new_full_blks == old_full_blks) {
            tail_from_slot = (st.seq_len <= W * B) ? new_full_blks : impl_->cfg.tail_slot();
        } else {
            const int32_t dst_slot = (new_seq_len <= W * B) ? new_full_blks : impl_->cfg.tail_slot();
            if (is_q8_hot) {
                impl_->materialize_from_host_to_hot_q8(st, new_full_blks * B, new_open,
                                                       static_cast<int64_t>(dst_slot) * B, ms);
            } else {
                const int64_t dst_off = static_cast<int64_t>(dst_slot) * B * row_elems;
                materialize_range_seq_f16(seq, layer, new_full_blks * B, new_open,
                                          st.hot_k + dst_off, st.hot_v + dst_off, main_stream);
            }
            tail_from_slot = dst_slot;
        }
    }
    if (impl_->is_paged) {
        // Ensure materialize_range_seq_f16 has finished reading block_table[new_full_blks] before releasing it.
        impl_->release_block_table_range(st, new_full_blks, M, ms);
    }
    impl_->rebuild_hot_slab_for_len(slot, new_seq_len, /*preserve_sparse=*/true, tail_from_slot, ms);
    if (impl_->is_paged) {
        st.host_valid_rows = new_full_blks * B;
    }
}
void BasinKvPool::truncate_layer(int32_t layer, int32_t new_seq_len, void* main_stream) {
    truncate_layer_seq(0, layer, new_seq_len, main_stream);
}

void BasinKvPool::truncate_seq(int32_t seq, int32_t new_seq_len, void* main_stream) {
    impl_->validate_seq(seq);
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) truncate_layer_seq(seq, l, new_seq_len, main_stream);
}

void BasinKvPool::truncate_all(int32_t new_seq_len, void* main_stream) {
    if (!impl_->initialized) return;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_all_if_dirty(to_stream(main_stream));
    for (int32_t s = 0; s < impl_->cfg.n_seqs; ++s) truncate_seq(s, new_seq_len, main_stream);
}

void BasinKvPool::copy_seq(int32_t src_seq, int32_t dst_seq, void* main_stream) {
    impl_->validate_seq(src_seq);
    impl_->validate_seq(dst_seq);
    if (src_seq == dst_seq) return;

    ScopedDevice dev(impl_->cfg.device_id);
    const gpu::Stream ms = to_stream(main_stream);
    const int32_t pair[2] = {src_seq, dst_seq};
    impl_->sync_seqs_if_dirty(pair, 2, ms);

    const int32_t L  = impl_->cfg.n_layers;
    const int32_t Hk = impl_->cfg.n_head_kv;
    const int32_t D  = impl_->cfg.head_dim;
    const int32_t B  = impl_->cfg.block_size;
    const int32_t W  = impl_->cfg.resident_blocks();
    const int32_t M  = impl_->cfg.max_blocks();
    const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
    const size_t  blk_kv_bytes = static_cast<size_t>(B) * hd;
    const size_t  blk_sc_elems = static_cast<size_t>(B);

    for (int32_t layer = 0; layer < L; ++layer) {
        wait_layer_ready_seq(src_seq, layer, main_stream);
        wait_layer_ready_seq(dst_seq, layer, main_stream);
        const int32_t src_slot = impl_->slot_index(src_seq, layer);
        const int32_t dst_slot = impl_->slot_index(dst_seq, layer);

        LayerState& src = impl_->layers[static_cast<size_t>(src_slot)];
        LayerState& dst = impl_->layers[static_cast<size_t>(dst_slot)];
        if (src.seq_len <= 0) {
            reset_layer_seq(dst_seq, layer, main_stream);
            continue;
        }

        const int32_t used_blks = (src.seq_len + B - 1) / B;
        const int32_t hot_blks  = std::min(W, used_blks);
        if (impl_->cfg.hot_is_q8()) {
            const size_t hot_q8_bytes = static_cast<size_t>(hot_blks) * static_cast<size_t>(B) *
                                        static_cast<size_t>(Hk) * static_cast<size_t>(D);
            const size_t hot_sc_bytes = static_cast<size_t>(hot_blks) * static_cast<size_t>(B) *
                                        static_cast<size_t>(Hk) * static_cast<size_t>(D / 32) * sizeof(uint16_t);
            bck(gpu::memcpy_async(dst.hot_k_q8, src.hot_k_q8, hot_q8_bytes, gpu::kDeviceToDevice, ms), "copy_seq hot_k_q8");
            bck(gpu::memcpy_async(dst.hot_v_q8, src.hot_v_q8, hot_q8_bytes, gpu::kDeviceToDevice, ms), "copy_seq hot_v_q8");
            bck(gpu::memcpy_async(dst.hot_k_scale, src.hot_k_scale, hot_sc_bytes, gpu::kDeviceToDevice, ms), "copy_seq hot_k_scale");
            bck(gpu::memcpy_async(dst.hot_v_scale, src.hot_v_scale, hot_sc_bytes, gpu::kDeviceToDevice, ms), "copy_seq hot_v_scale");
        } else {
            const size_t hot_bytes = static_cast<size_t>(hot_blks) * static_cast<size_t>(B) *
                                     static_cast<size_t>(Hk) * static_cast<size_t>(D) * sizeof(uint16_t);
            bck(gpu::memcpy_async(dst.hot_k, src.hot_k, hot_bytes, gpu::kDeviceToDevice, ms), "copy_seq hot_k");
            bck(gpu::memcpy_async(dst.hot_v, src.hot_v, hot_bytes, gpu::kDeviceToDevice, ms), "copy_seq hot_v");
        }

        const int32_t host_blks = std::max(src.flushed_blks, (src.host_valid_rows + B - 1) / B);
        if (impl_->is_paged) {
            // O(M) CoW share: release dst's old physical blocks, then shallow-copy block_table & incref.
            impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);
            impl_->release_block_table_range(dst, 0, M, ms);
            for (int32_t b = 0; b < host_blks && b < M; ++b) {
                const int32_t phys = src.h_block_table[b];
                dst.h_block_table[b] = phys;
                if (phys >= 0) impl_->incref_phys_block_synced(phys);
            }
        } else if (host_blks > 0) {
            const size_t hb = static_cast<size_t>(host_blks);
            if (impl_->use_uva) {
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t kv_off = static_cast<size_t>(h) * static_cast<size_t>(M) * blk_kv_bytes;
                    const size_t sc_off = static_cast<size_t>(h) * static_cast<size_t>(M) * blk_sc_elems;
                    bck(gpu::memcpy_async(dst.dev_host_k_i8 + kv_off, src.dev_host_k_i8 + kv_off,
                                          hb * blk_kv_bytes, gpu::kDeviceToDevice, ms), "copy_seq host_k");
                    bck(gpu::memcpy_async(dst.dev_host_v_i8 + kv_off, src.dev_host_v_i8 + kv_off,
                                          hb * blk_kv_bytes, gpu::kDeviceToDevice, ms), "copy_seq host_v");
                    bck(gpu::memcpy_async(dst.dev_host_sk + sc_off, src.dev_host_sk + sc_off,
                                          hb * blk_sc_elems * sizeof(float), gpu::kDeviceToDevice, ms), "copy_seq host_sk");
                    bck(gpu::memcpy_async(dst.dev_host_sv + sc_off, src.dev_host_sv + sc_off,
                                          hb * blk_sc_elems * sizeof(float), gpu::kDeviceToDevice, ms), "copy_seq host_sv");
                }
            } else {
                bck(gpu::stream_synchronize(ms), "copy_seq non-uva sync");
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t kv_off = static_cast<size_t>(h) * static_cast<size_t>(M) * blk_kv_bytes;
                    const size_t sc_off = static_cast<size_t>(h) * static_cast<size_t>(M) * blk_sc_elems;
                    std::memcpy(dst.host_k_i8 + kv_off, src.host_k_i8 + kv_off, hb * blk_kv_bytes);
                    std::memcpy(dst.host_v_i8 + kv_off, src.host_v_i8 + kv_off, hb * blk_kv_bytes);
                    std::memcpy(dst.host_k_scale + sc_off, src.host_k_scale + sc_off, hb * blk_sc_elems * sizeof(float));
                    std::memcpy(dst.host_v_scale + sc_off, src.host_v_scale + sc_off, hb * blk_sc_elems * sizeof(float));
                }
            }
        }

        if (src.flushed_blks > 0 && impl_->cfg.layer_has_summary(layer)) {
            const size_t fb = static_cast<size_t>(src.flushed_blks);
            if (impl_->cfg.index_mode == BasinIndexMode::kSphereInt4) {
                const size_t packed_d = static_cast<size_t>(D / 2);
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t hm_off = static_cast<size_t>(h) * static_cast<size_t>(M);
                    bck(gpu::memcpy_async(dst.sphere_packed + hm_off * packed_d, src.sphere_packed + hm_off * packed_d,
                                          fb * packed_d, gpu::kDeviceToDevice, ms), "copy_seq sphere_packed");
                    bck(gpu::memcpy_async(dst.sphere_scale + hm_off, src.sphere_scale + hm_off,
                                          fb * sizeof(float), gpu::kDeviceToDevice, ms), "copy_seq sphere_scale");
                    bck(gpu::memcpy_async(dst.sphere_radii + hm_off * 2u, src.sphere_radii + hm_off * 2u,
                                          fb * 2u * sizeof(uint16_t), gpu::kDeviceToDevice, ms), "copy_seq sphere_radii");
                }
            } else {
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t hm_off = static_cast<size_t>(h) * static_cast<size_t>(M);
                    bck(gpu::memcpy_async(dst.idx_k_min + hm_off * static_cast<size_t>(D),
                                          src.idx_k_min + hm_off * static_cast<size_t>(D),
                                          fb * static_cast<size_t>(D), gpu::kDeviceToDevice, ms), "copy_seq idx_k_min");
                    bck(gpu::memcpy_async(dst.idx_k_max + hm_off * static_cast<size_t>(D),
                                          src.idx_k_max + hm_off * static_cast<size_t>(D),
                                          fb * static_cast<size_t>(D), gpu::kDeviceToDevice, ms), "copy_seq idx_k_max");
                    bck(gpu::memcpy_async(dst.idx_smin + hm_off, src.idx_smin + hm_off,
                                          fb * sizeof(float), gpu::kDeviceToDevice, ms), "copy_seq idx_smin");
                    bck(gpu::memcpy_async(dst.idx_smax + hm_off, src.idx_smax + hm_off,
                                          fb * sizeof(float), gpu::kDeviceToDevice, ms), "copy_seq idx_smax");
                }
            }
        }

        if (src.tail_k_min != nullptr) {
            const size_t tail_bytes = static_cast<size_t>(Hk) * static_cast<size_t>(D) * sizeof(float);
            bck(gpu::memcpy_async(dst.tail_k_min, src.tail_k_min, tail_bytes, gpu::kDeviceToDevice, ms), "copy_seq tail_k_min");
            bck(gpu::memcpy_async(dst.tail_k_max, src.tail_k_max, tail_bytes, gpu::kDeviceToDevice, ms), "copy_seq tail_k_max");
        }

        bck(gpu::memcpy_async(dst.gpu_to_cpu, src.gpu_to_cpu,
                              static_cast<size_t>(Hk) * static_cast<size_t>(W) * sizeof(int32_t),
                              gpu::kDeviceToDevice, ms), "copy_seq g2c");
        bck(gpu::memcpy_async(dst.cpu_to_gpu, src.cpu_to_gpu,
                              static_cast<size_t>(Hk) * static_cast<size_t>(M) * sizeof(int32_t),
                              gpu::kDeviceToDevice, ms), "copy_seq c2g");
        bck(gpu::memcpy_async(dst.last_selected_step, src.last_selected_step,
                              static_cast<size_t>(Hk) * static_cast<size_t>(W) * sizeof(int64_t),
                              gpu::kDeviceToDevice, ms), "copy_seq lrs");
        bck(gpu::memcpy_async(dst.admitted_counter, src.admitted_counter,
                              sizeof(uint64_t), gpu::kDeviceToDevice, ms), "copy_seq admitted");

        const long long eff = (src.seq_len <= W * B)
            ? static_cast<long long>(src.seq_len - 1)
            : static_cast<long long>((W - 1) * B + ((src.seq_len - 1) % B));
        dispatch_set_scalars(dst.d_scalars, src.seq_len, src.step, eff, ms);

        dst.seq_len = src.seq_len;
        dst.flushed_blks = src.flushed_blks;
        dst.host_valid_rows = src.host_valid_rows;
        dst.step = src.step;
        dst.device_state_dirty = false;
    }
}

void BasinKvPool::append_prefill_chunk_seq_f32(int32_t seq, int32_t layer, const float* k_f32, const float* v_f32,
                                               int32_t start_pos, int32_t n_tokens, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (n_tokens <= 0) return;
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null prefill k/v pointer");
    if (start_pos < 0 || start_pos + n_tokens > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: prefill chunk exceeds max_seq_len");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    if (start_pos < st.seq_len) {
        truncate_layer_seq(seq, layer, start_pos, main_stream);
    } else if (start_pos > st.seq_len) {
        throw std::invalid_argument("BasinKV: non-contiguous prefill chunk (start_pos > seq_len)");
    } else {
        impl_->ensure_completed_tail_flushed(st, ms);
    }

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t row_elems = H * D;
    const int32_t end_pos = start_pos + n_tokens;

    int32_t cur_pos = start_pos;
    int32_t in_off  = 0;

    // Two-phase atomic upfront lease of all cold blocks that this prefill chunk will seal (zero leak on OOM).
    if (impl_->is_paged) {
        const int32_t first_sealed_blk = start_pos / B;
        const int32_t end_sealed_blks  = end_pos / B;
        if (end_sealed_blks > first_sealed_blk) {
            impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);
            int32_t need = 0;
            for (int32_t b = first_sealed_blk; b < end_sealed_blks; ++b) {
                const int32_t op = st.h_block_table[b];
                if (op < 0 || impl_->h_refcount[op] > 1) ++need;
            }
            if (need > 0) {
                auto lease = impl_->acquire_blocks_lease(need, ms);
                size_t li = 0;
                for (int32_t b = first_sealed_blk; b < end_sealed_blks; ++b) {
                    const int32_t op = st.h_block_table[b];
                    if (op < 0 || impl_->h_refcount[op] > 1) {
                        st.h_block_table[b] = lease.blocks[li++];
                        if (op >= 0) impl_->decref_phys_block_synced(op);
                    }
                }
                lease.committed = true;
            }
        }
    }

    const bool is_q8_hot = impl_->cfg.hot_is_q8();

    // 1) Mid-block open tail completion / extension
    if (cur_pos % B != 0) {
        const int32_t blk  = cur_pos / B;
        const int32_t off  = cur_pos - blk * B;
        const int32_t take = std::min(n_tokens, B - off);
        const int32_t hslot = (blk < W) ? blk : impl_->cfg.tail_slot();
        if (is_q8_hot) {
            dispatch_copy_f32_to_q8_rows(k_f32, v_f32, st.hot_k_q8, st.hot_v_q8,
                                         st.hot_k_scale, st.hot_v_scale,
                                         in_off, static_cast<int64_t>(hslot) * B + off, take, row_elems, ms);
        } else {
            dispatch_copy_f32_to_f16_rows(k_f32, v_f32, st.hot_k, st.hot_v,
                                          in_off, static_cast<int64_t>(hslot) * B + off, take, row_elems, ms);
        }
        cur_pos += take;
        in_off  += take;
        if (cur_pos % B == 0) {
            impl_->launch_seal_hot_slot(st, hslot, blk, ms);
            st.flushed_blks = blk + 1;
            st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
        }
    }

    // 2) Bulk-quantize & seal complete blocks wholly inside the chunk
    const int32_t rem_full_blks = (end_pos - cur_pos) / B;
    if (rem_full_blks > 0) {
        const int32_t blk0 = cur_pos / B;
        impl_->launch_seal_prefill_blocks(st, k_f32, v_f32, blk0, rem_full_blks, in_off, ms);
        if (end_pos <= W * B) {
            if (is_q8_hot) {
                dispatch_copy_f32_to_q8_rows(k_f32, v_f32, st.hot_k_q8, st.hot_v_q8,
                                             st.hot_k_scale, st.hot_v_scale,
                                             in_off, cur_pos, rem_full_blks * B, row_elems, ms);
            } else {
                dispatch_copy_f32_to_f16_rows(k_f32, v_f32, st.hot_k, st.hot_v,
                                              in_off, cur_pos, rem_full_blks * B, row_elems, ms);
            }
        }
        cur_pos += rem_full_blks * B;
        in_off  += rem_full_blks * B;
        st.flushed_blks = blk0 + rem_full_blks;
        st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
    }

    // 3) Trailing partial open block
    const int32_t tail_rem = end_pos - cur_pos;
    int32_t open_slot = -1;
    if (tail_rem > 0) {
        const int32_t blk = cur_pos / B;
        open_slot = (end_pos <= W * B) ? blk : impl_->cfg.tail_slot();
        if (is_q8_hot) {
            dispatch_copy_f32_to_q8_rows(k_f32, v_f32, st.hot_k_q8, st.hot_v_q8,
                                         st.hot_k_scale, st.hot_v_scale,
                                         in_off, static_cast<int64_t>(open_slot) * B, tail_rem, row_elems, ms);
        } else {
            dispatch_copy_f32_to_f16_rows(k_f32, v_f32, st.hot_k, st.hot_v,
                                          in_off, static_cast<int64_t>(open_slot) * B, tail_rem, row_elems, ms);
        }
    }

    // 4) Update page tables & hot slab
    if (end_pos <= W * B) {
        const int32_t n_blks = (end_pos + B - 1) / B;
        const int32_t M = impl_->cfg.max_blocks();
        std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
        std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
        std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t b = 0; b < n_blks; ++b) {
                g2c[static_cast<size_t>(h) * W + b] = b;
                c2g[static_cast<size_t>(h) * M + b] = b;
            }
        }
        bck(gpu::memcpy_async(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), gpu::kHostToDevice, ms), "short g2c");
        bck(gpu::memcpy_async(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), gpu::kHostToDevice, ms), "short c2g");
        bck(gpu::memcpy_async(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), gpu::kHostToDevice, ms), "short lrs");
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (end_pos - 1) / B;
            const int32_t valid_in_last = (end_pos % B == 0) ? B : (end_pos % B);
            if (is_q8_hot) {
                dispatch_recompute_tail_extrema_q8(st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max,
                                                   H, B, D, last_blk, valid_in_last, ms);
            } else {
                dispatch_recompute_tail_extrema(st.hot_k, st.tail_k_min, st.tail_k_max,
                                                H, B, D, last_blk, valid_in_last, ms);
            }
        }
        st.seq_len = end_pos;
        dispatch_set_scalars(st.d_scalars, st.seq_len, st.step,
                             static_cast<long long>(end_pos - 1), ms);
    } else {
        impl_->rebuild_hot_slab_for_len(slot, end_pos, /*preserve_sparse=*/true,
                                        (tail_rem > 0) ? open_slot : -1, ms);
    }
}
void BasinKvPool::append_prefill_chunk_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                           int32_t start_pos, int32_t n_tokens, void* main_stream) {
    append_prefill_chunk_seq_f32(0, layer, k_f32, v_f32, start_pos, n_tokens, main_stream);
}

void BasinKvPool::pad_zeros_seq(int32_t seq, int32_t layer, int32_t target_len, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (target_len < 0 || target_len > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: pad_zeros target_len out of range");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    if (st.seq_len >= target_len) return;

    const int32_t gap       = target_len - st.seq_len;
    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const int32_t chunk_cap = std::min<int32_t>(gap, 2048);
    const size_t  zero_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(row_elems) * sizeof(float);

    float* zero_f32 = nullptr;
    bck(gpu::malloc_device(&zero_f32, zero_bytes), "pad_zeros malloc");
    try {
        bck(gpu::memset_async(zero_f32, 0, zero_bytes, ms), "pad_zeros memset");
        for (int32_t cur = st.seq_len; cur < target_len; ) {
            const int32_t m = std::min(target_len - cur, chunk_cap);
            append_prefill_chunk_seq_f32(seq, layer, zero_f32, zero_f32, cur, m, main_stream);
            cur += m;
        }
        if (ms) bck(gpu::stream_synchronize(ms), "pad_zeros sync");
        else    bck(gpu::device_synchronize(), "pad_zeros sync");
    } catch (...) {
        if (ms) (void) gpu::stream_synchronize(ms);
        else    (void) gpu::device_synchronize();
        gpu::free_device(zero_f32);
        throw;
    }
    gpu::free_device(zero_f32);
}
void BasinKvPool::pad_zeros(int32_t layer, int32_t target_len, void* main_stream) {
    pad_zeros_seq(0, layer, target_len, main_stream);
}

void BasinKvPool::materialize_range_seq_f16(int32_t seq, int32_t layer, int32_t row0, int32_t count,
                                            uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (count <= 0) return;
    if (!dst_k_f16 || !dst_v_f16) throw std::invalid_argument("BasinKV: null materialize destination");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    impl_->ensure_completed_tail_flushed(st, ms);
    if (row0 < 0 || row0 + count > st.seq_len)
        throw std::out_of_range("BasinKV: materialize_range_f16 out of seq_len bounds");

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t flushed_rows = st.flushed_blks * B;
    const int32_t tail_slot = (st.seq_len <= W * B) ? st.flushed_blks : impl_->cfg.tail_slot();

    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (impl_->use_uva) {
        if (is_q8_hot) {
            impl_->launch_materialize_q8(impl_->cold_dev_k(st), impl_->cold_dev_v(st),
                                         impl_->cold_dev_sk(st), impl_->cold_dev_sv(st),
                                         st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                         dst_k_f16, dst_v_f16,
                                         impl_->is_paged ? st.d_block_table : nullptr,
                                         M, row0, count, flushed_rows, tail_slot, ms);
        } else {
            impl_->launch_materialize(impl_->cold_dev_k(st), impl_->cold_dev_v(st),
                                      impl_->cold_dev_sk(st), impl_->cold_dev_sv(st),
                                      st.hot_k, st.hot_v, dst_k_f16, dst_v_f16,
                                      impl_->is_paged ? st.d_block_table : nullptr,
                                      M, row0, count, flushed_rows, tail_slot, ms);
        }
    } else {
        if (impl_->is_paged) impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);
        const int32_t row_end  = row0 + count;
        const int32_t host_end = std::min(row_end, flushed_rows);
        if (row0 < host_end) {
            const int32_t b0 = row0 / B;
            const int32_t b1 = (host_end + B - 1) / B;
            const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, impl_->stage_cap_blks / H);
            int8_t* hk_base = impl_->cold_host_k(st);
            int8_t* hv_base = impl_->cold_host_v(st);
            float*  sk_base = impl_->cold_host_sk(st);
            float*  sv_base = impl_->cold_host_sv(st);
            for (int32_t blk = b0; blk < b1; blk += max_tile) {
                const int32_t nb = std::min(b1 - blk, max_tile);
                if (impl_->is_paged) {
                    for (int32_t bi = 0; bi < nb; ++bi) {
                        const int32_t lb = blk + bi;
                        for (int32_t h = 0; h < H; ++h) {
                            size_t src_off = 0;
                            if (!impl_->host_block_index(st, h, lb, src_off)) continue;
                            const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(nb) + static_cast<size_t>(bi);
                            bck(gpu::memcpy_async(impl_->stage_k_dev + dst_off * be, hk_base + src_off * be, be, gpu::kHostToDevice, ms), "non-uva paged mat k");
                            bck(gpu::memcpy_async(impl_->stage_v_dev + dst_off * be, hv_base + src_off * be, be, gpu::kHostToDevice, ms), "non-uva paged mat v");
                            bck(gpu::memcpy_async(impl_->stage_sk_dev + dst_off * B, sk_base + src_off * B, static_cast<size_t>(B) * sizeof(float), gpu::kHostToDevice, ms), "non-uva paged mat sk");
                            bck(gpu::memcpy_async(impl_->stage_sv_dev + dst_off * B, sv_base + src_off * B, static_cast<size_t>(B) * sizeof(float), gpu::kHostToDevice, ms), "non-uva paged mat sv");
                        }
                    }
                } else {
                    for (int32_t h = 0; h < H; ++h) {
                        const size_t src_off = static_cast<size_t>(h) * M + static_cast<size_t>(blk);
                        const size_t dst_off = static_cast<size_t>(h) * nb;
                        bck(gpu::memcpy_async(impl_->stage_k_dev + dst_off * be, hk_base + src_off * be, static_cast<size_t>(nb) * be, gpu::kHostToDevice, ms), "non-uva mat k");
                        bck(gpu::memcpy_async(impl_->stage_v_dev + dst_off * be, hv_base + src_off * be, static_cast<size_t>(nb) * be, gpu::kHostToDevice, ms), "non-uva mat v");
                        bck(gpu::memcpy_async(impl_->stage_sk_dev + dst_off * B, sk_base + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), gpu::kHostToDevice, ms), "non-uva mat sk");
                        bck(gpu::memcpy_async(impl_->stage_sv_dev + dst_off * B, sv_base + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), gpu::kHostToDevice, ms), "non-uva mat sv");
                    }
                }
                const int32_t tr0 = std::max(row0, blk * B);
                const int32_t tr1 = std::min(host_end, (blk + nb) * B);
                const int32_t tc  = tr1 - tr0;
                const int32_t local_row0  = tr0 - blk * B;
                const int64_t dst_row_off = static_cast<int64_t>(tr0 - row0) * H * D;
                impl_->launch_materialize(impl_->stage_k_dev, impl_->stage_v_dev,
                                          impl_->stage_sk_dev, impl_->stage_sv_dev,
                                          nullptr, nullptr,
                                          dst_k_f16 + dst_row_off, dst_v_f16 + dst_row_off,
                                          nullptr,
                                          nb, local_row0, tc, nb * B, tail_slot, ms);
                bck(gpu::stream_synchronize(ms), "non-uva mat sync");
            }
        }
        if (row_end > flushed_rows) {
            const int32_t tr0 = std::max(row0, flushed_rows);
            const int32_t tc  = row_end - tr0;
            const int64_t src_row0 = static_cast<int64_t>(tail_slot) * B + (tr0 - flushed_rows);
            const int64_t dst_row0 = static_cast<int64_t>(tr0 - row0);
            if (is_q8_hot) {
                dispatch_dequant_q8_to_f16_rows(st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                                dst_k_f16, dst_v_f16, src_row0, dst_row0, tc, H * D, ms);
            } else {
                const size_t row_bytes = static_cast<size_t>(H) * D * sizeof(uint16_t);
                const size_t src_off   = static_cast<size_t>(src_row0) * H * D;
                const size_t dst_off   = static_cast<size_t>(dst_row0) * H * D;
                bck(gpu::memcpy_async(dst_k_f16 + dst_off, st.hot_k + src_off, static_cast<size_t>(tc) * row_bytes, gpu::kDeviceToDevice, ms), "mat tail k");
                bck(gpu::memcpy_async(dst_v_f16 + dst_off, st.hot_v + src_off, static_cast<size_t>(tc) * row_bytes, gpu::kDeviceToDevice, ms), "mat tail v");
            }
        }
    }
}
void BasinKvPool::materialize_range_f16(int32_t layer, int32_t row0, int32_t count,
                                        uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream) {
    materialize_range_seq_f16(0, layer, row0, count, dst_k_f16, dst_v_f16, main_stream);
}

void BasinKvPool::append_decode_token_seq_f32(int32_t seq, int32_t layer, const float* k_f32, const float* v_f32,
                                              int32_t pos, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null decode k/v pointer");
    if (pos < 0 || pos >= impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: decode pos out of bounds");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    if (pos < st.seq_len) {
        truncate_layer_seq(seq, layer, pos, main_stream);
    } else if (pos > st.seq_len) {
        throw std::invalid_argument("BasinKV: non-contiguous decode append (pos > seq_len)");
    }

    const int32_t B = impl_->cfg.block_size;
    if (pos > 0 && (pos % B) == 0) {
        const int32_t prev_blk = (pos / B) - 1;
        if (impl_->use_uva) {
            if (impl_->is_paged) {
                // Contract S2: zero-sync GPU allocation micro-kernel on steady-state UVA eager decode
                // (required for Metal direct-chunked doorbell / P1-B batch-MTP with --basinkv).
                dispatch_alloc_phys_blk_if_boundary(
                    st.d_block_table, impl_->d_free_stack, impl_->d_free_top,
                    impl_->d_refcount, impl_->d_pool_oom, st.d_scalars, nullptr,
                    impl_->cfg.max_blocks(), B, impl_->cfg.max_seq_len, pos, impl_->pool_cap, ms);
                impl_->pool_gpu_dirty = true;
                impl_->approx_free_blocks = std::max<int32_t>(0, impl_->approx_free_blocks - 1);
                impl_->launch_flush_rotate_seal(st, impl_->pool_cap, -1,
                                                impl_->pool_dev_k_i8, impl_->pool_dev_v_i8,
                                                impl_->pool_dev_sk, impl_->pool_dev_sv,
                                                pos, st.step, nullptr, /*use_dev_scalars=*/false,
                                                /*is_paged_bm=*/true, ms);
            } else {
                impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), prev_blk,
                                                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                                pos, st.step, nullptr, /*use_dev_scalars=*/false,
                                                /*is_paged_bm=*/false, ms);
            }
        } else {
            if (impl_->is_paged) {
                (void) impl_->cow_prepare_write_block(st, prev_blk, /*preserve_rows=*/0, ms);
            }
            impl_->launch_flush_rotate_seal(st, 1, 0,
                                            impl_->stage_k_dev, impl_->stage_v_dev, impl_->stage_sk_dev, impl_->stage_sv_dev,
                                            pos, st.step, nullptr, /*use_dev_scalars=*/false,
                                            /*is_paged_bm=*/false, ms);
            const size_t hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
            const size_t be = static_cast<size_t>(B) * hd;
            int8_t* hk_base = impl_->cold_host_k(st);
            int8_t* hv_base = impl_->cold_host_v(st);
            float*  sk_base = impl_->cold_host_sk(st);
            float*  sv_base = impl_->cold_host_sv(st);
            for (int32_t h = 0; h < impl_->cfg.n_head_kv; ++h) {
                size_t dst_off = 0;
                if (!impl_->host_block_index(st, h, prev_blk, dst_off)) continue;
                bck(gpu::memcpy_async(hk_base + dst_off * be, impl_->stage_k_dev + static_cast<size_t>(h) * be, be, gpu::kDeviceToHost, ms), "non-uva flush k");
                bck(gpu::memcpy_async(hv_base + dst_off * be, impl_->stage_v_dev + static_cast<size_t>(h) * be, be, gpu::kDeviceToHost, ms), "non-uva flush v");
                bck(gpu::memcpy_async(sk_base + dst_off * B, impl_->stage_sk_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), gpu::kDeviceToHost, ms), "non-uva flush sk");
                bck(gpu::memcpy_async(sv_base + dst_off * B, impl_->stage_sv_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), gpu::kDeviceToHost, ms), "non-uva flush sv");
            }
            bck(gpu::stream_synchronize(ms), "non-uva flush sync");
        }
        st.flushed_blks = prev_blk + 1;
        st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
    }

    impl_->launch_append_decode(st, k_f32, v_f32, nullptr, nullptr, pos, st.step, ms);
    st.seq_len = pos + 1;
}
void BasinKvPool::append_decode_token_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                          int32_t pos, void* main_stream) {
    append_decode_token_seq_f32(0, layer, k_f32, v_f32, pos, main_stream);
}

void BasinKvPool::submit_lookahead_seq_f32(int32_t seq, int32_t layer, const float* q_f32,
                                           void* main_stream, int32_t cap_override) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (!q_f32) throw std::invalid_argument("BasinKV: null lookahead q pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : impl_->cfg.transfer_cap;
    const int32_t q_elems = impl_->cfg.n_head_q * impl_->cfg.head_dim;
    dispatch_stage_q_inc_step(st.q_staging, q_f32, q_elems, st.d_step_ptr(), ms);
    ++st.step;

    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    if (st.seq_len <= W * B || impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;
    // Externally scored layer (--basinkv-qsa trunk) has no Quest/Sphere lookahead to run; its blocks
    // are selected by submit_select_from_scores_seq(). Degrade to "no lookahead" instead of scoring null.
    if (!st.idx_k_min && !st.sphere_packed) return;

    const int32_t nb = (st.seq_len + B - 1) / B;
    const int32_t elig_start = impl_->cfg.sink_blocks;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    if (elig_end <= elig_start) return;

    // Stream-ordered directly on main_stream (zero cross-stream race on Metal UMA)
    impl_->launch_score(slot, st.q_staging, impl_->shared_scores, elig_start, elig_end, nullptr, ms);
    impl_->launch_topk_evict_rebind(st, impl_->shared_scores, elig_start, elig_end,
                                    nullptr, nullptr, eff_cap, st.step, ms);
    if (impl_->use_uva) {
        impl_->launch_uva_gather(st, eff_cap, ms);
    } else {
        impl_->run_non_uva_gather(st, eff_cap, ms);
    }
}
void BasinKvPool::submit_lookahead_f32(int32_t layer, const float* q_f32, void* main_stream, int32_t cap_override) {
    submit_lookahead_seq_f32(0, layer, q_f32, main_stream, cap_override);
}

void basinkv_qsa_reduce_blocks(const float* qsa_scores, int32_t n_qsa_blocks, float* out,
                               int32_t n_out_blocks, int32_t out_stride, int32_t ratio,
                               int32_t n_kv, void* stream) {
    if (!qsa_scores || !out || n_out_blocks <= 0 || n_qsa_blocks <= 0 || ratio <= 0 || n_kv <= 0 ||
        out_stride < n_out_blocks)
        return;
    BasinArgs a;
    a.p[0] = qsa_scores;
    a.p[1] = out;
    a.n[0] = n_qsa_blocks;
    a.n[1] = n_out_blocks;
    a.n[2] = out_stride;
    a.n[3] = ratio;
    a.n[4] = n_kv;
    ResBuilder rb;
    rb.add(qsa_scores, gpu::metal::Access::R);
    rb.add(out, gpu::metal::Access::W);
    run_kernel("bkv_qsa_reduce_blocks", a, to_stream(stream), {grid_div(n_out_blocks, 256), 1, 1}, 256, rb);
}

void BasinKvPool::submit_select_from_scores_seq(int32_t seq, int32_t layer, const float* scores_dev,
                                                void* main_stream, int32_t cap_override) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (!scores_dev) throw std::invalid_argument("BasinKV: null score plane for select");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    ++st.step;
    dispatch_set_step(st.d_scalars, st.step, ms);

    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    // Short context (<= W * B): every block is resident linearly, nothing to select or fetch.
    if (st.seq_len <= W * B || impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;

    const int32_t nb = (st.seq_len + B - 1) / B;
    const int32_t elig_start = impl_->cfg.sink_blocks;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    if (elig_end <= elig_start) return;

    // Single-stream UMA: stream-ordered directly on main_stream (zero redundant D2D copy).
    impl_->launch_topk_evict_rebind(st, scores_dev, elig_start, elig_end,
                                    nullptr, nullptr, eff_cap, st.step, ms);
    if (impl_->use_uva) {
        impl_->launch_uva_gather(st, eff_cap, ms);
    } else {
        impl_->run_non_uva_gather(st, eff_cap, ms);
    }
}
void BasinKvPool::submit_select_from_scores(int32_t layer, const float* scores_dev,
                                            void* main_stream, int32_t cap_override) {
    submit_select_from_scores_seq(0, layer, scores_dev, main_stream, cap_override);
}

void BasinKvPool::append_decode_token_graph_seq_f32(int32_t seq, int32_t layer, const float* k_f32, const float* v_f32,
                                                    const long long* d_pos_ptr, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (!impl_->use_uva) throw std::logic_error("BasinKV: graph decode requires UVA");
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null graph decode k/v pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];

    if (impl_->is_paged) {
        dispatch_alloc_phys_blk_if_boundary(
            st.d_block_table, impl_->d_free_stack, impl_->d_free_top,
            impl_->d_refcount, impl_->d_pool_oom, st.d_scalars, d_pos_ptr,
            impl_->cfg.max_blocks(), impl_->cfg.block_size, impl_->cfg.max_seq_len,
            -1, impl_->pool_cap, ms);
        impl_->pool_gpu_dirty = true;
        impl_->launch_flush_rotate_seal(st, impl_->pool_cap, -1,
                                        impl_->pool_dev_k_i8, impl_->pool_dev_v_i8,
                                        impl_->pool_dev_sk, impl_->pool_dev_sv,
                                        -1, 0, d_pos_ptr, /*use_dev_scalars=*/true,
                                        /*is_paged_bm=*/true, ms);
    } else {
        impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), -1,
                                        st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                        -1, 0, d_pos_ptr, /*use_dev_scalars=*/true,
                                        /*is_paged_bm=*/false, ms);
    }
    impl_->launch_append_decode(st, k_f32, v_f32, d_pos_ptr, st.d_step_ptr(), -1, 0, ms);
    st.device_state_dirty = true;
}
void BasinKvPool::append_decode_token_graph_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                                const long long* d_pos_ptr, void* main_stream) {
    append_decode_token_graph_seq_f32(0, layer, k_f32, v_f32, d_pos_ptr, main_stream);
}

void BasinKvPool::submit_lookahead_graph_seq_f32(int32_t seq, int32_t layer, const float* q_f32,
                                                 void* main_stream, int32_t cap_override) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (!impl_->use_uva) throw std::logic_error("BasinKV: graph lookahead requires UVA");
    if (!q_f32) throw std::invalid_argument("BasinKV: null graph lookahead q pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];

    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : impl_->cfg.transfer_cap;
    const int32_t q_elems = impl_->cfg.n_head_q * impl_->cfg.head_dim;
    dispatch_stage_q_inc_step(st.q_staging, q_f32, q_elems, st.d_step_ptr(), ms);
    st.device_state_dirty = true;

    if (impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;
    // Externally scored layer (--basinkv-qsa trunk): nothing to score here (see submit_lookahead_seq_f32).
    if (!st.idx_k_min && !st.sphere_packed) return;

    // 100% stream-ordered on main_stream inside Metal graph capture (ICB-compatible)
    impl_->launch_score(slot, st.q_staging, impl_->shared_scores,
                        impl_->cfg.sink_blocks, 0, st.d_seq_len_ptr(), ms);
    impl_->launch_topk_evict_rebind(st, impl_->shared_scores, impl_->cfg.sink_blocks, 0,
                                    st.d_seq_len_ptr(), st.d_step_ptr(), eff_cap, 0, ms);
    impl_->launch_uva_gather(st, eff_cap, ms);
}
void BasinKvPool::submit_lookahead_graph_f32(int32_t layer, const float* q_f32, void* main_stream, int32_t cap_override) {
    submit_lookahead_graph_seq_f32(0, layer, q_f32, main_stream, cap_override);
}

void BasinKvPool::export_rows_seq_f16(int32_t seq, int32_t layer, int32_t first, int32_t count,
                                      uint16_t* dst_k_host, uint16_t* dst_v_host, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (count <= 0) return;
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t  row_bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
    const int32_t chunk_cap = std::min<int32_t>(count, 2048);

    uint16_t *tmp_k = nullptr, *tmp_v = nullptr;
    bck(gpu::malloc_device(&tmp_k, static_cast<size_t>(chunk_cap) * row_bytes), "export tmp_k");
    try {
        bck(gpu::malloc_device(&tmp_v, static_cast<size_t>(chunk_cap) * row_bytes), "export tmp_v");
        for (int32_t off = 0; off < count; off += chunk_cap) {
            const int32_t m = std::min(count - off, chunk_cap);
            materialize_range_seq_f16(seq, layer, first + off, m, tmp_k, tmp_v, main_stream);
            bck(gpu::memcpy_async(dst_k_host + static_cast<size_t>(off) * row_elems, tmp_k,
                                  static_cast<size_t>(m) * row_bytes, gpu::kDeviceToHost, ms), "export d2h k");
            bck(gpu::memcpy_async(dst_v_host + static_cast<size_t>(off) * row_elems, tmp_v,
                                  static_cast<size_t>(m) * row_bytes, gpu::kDeviceToHost, ms), "export d2h v");
            bck(gpu::stream_synchronize(ms), "export sync");
        }
    } catch (...) {
        if (tmp_v) gpu::free_device(tmp_v);
        if (tmp_k) gpu::free_device(tmp_k);
        throw;
    }
    gpu::free_device(tmp_v);
    gpu::free_device(tmp_k);
}
void BasinKvPool::export_rows_f16(int32_t layer, int32_t first, int32_t count,
                                  uint16_t* dst_k_host, uint16_t* dst_v_host, void* main_stream) {
    export_rows_seq_f16(0, layer, first, count, dst_k_host, dst_v_host, main_stream);
}

void BasinKvPool::import_rows_seq_f16(int32_t seq, int32_t layer, const uint16_t* src_k_host, const uint16_t* src_v_host,
                                      int32_t first, int32_t count, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (count <= 0) return;
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    const int32_t row_elems     = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t  row_f16_bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
    const size_t  row_f32_bytes = static_cast<size_t>(row_elems) * sizeof(float);
    const int32_t chunk_cap     = std::min<int32_t>(count, 2048);

    uint16_t *hk = nullptr, *hv = nullptr;
    float *fk = nullptr, *fv = nullptr;
    try {
        bck(gpu::malloc_device(&hk, static_cast<size_t>(chunk_cap) * row_f16_bytes), "import hk");
        bck(gpu::malloc_device(&hv, static_cast<size_t>(chunk_cap) * row_f16_bytes), "import hv");
        bck(gpu::malloc_device(&fk, static_cast<size_t>(chunk_cap) * row_f32_bytes), "import fk");
        bck(gpu::malloc_device(&fv, static_cast<size_t>(chunk_cap) * row_f32_bytes), "import fv");
        for (int32_t off = 0; off < count; off += chunk_cap) {
            const int32_t m = std::min(count - off, chunk_cap);
            const int64_t elems = static_cast<int64_t>(m) * row_elems;
            bck(gpu::memcpy_async(hk, src_k_host + static_cast<size_t>(off) * row_elems,
                                  static_cast<size_t>(m) * row_f16_bytes, gpu::kHostToDevice, ms), "import h2d k");
            bck(gpu::memcpy_async(hv, src_v_host + static_cast<size_t>(off) * row_elems,
                                  static_cast<size_t>(m) * row_f16_bytes, gpu::kHostToDevice, ms), "import h2d v");
            dispatch_f16_to_f32(hk, fk, elems, ms);
            dispatch_f16_to_f32(hv, fv, elems, ms);
            append_prefill_chunk_seq_f32(seq, layer, fk, fv, first + off, m, main_stream);
            bck(gpu::stream_synchronize(ms), "import sync");
        }
    } catch (...) {
        if (fv) gpu::free_device(fv);
        if (fk) gpu::free_device(fk);
        if (hv) gpu::free_device(hv);
        if (hk) gpu::free_device(hk);
        throw;
    }
    gpu::free_device(fv);
    gpu::free_device(fk);
    gpu::free_device(hv);
    gpu::free_device(hk);
}
void BasinKvPool::import_rows_f16(int32_t layer, const uint16_t* src_k_host, const uint16_t* src_v_host,
                                  int32_t first, int32_t count, void* main_stream) {
    import_rows_seq_f16(0, layer, src_k_host, src_v_host, first, count, main_stream);
}

size_t BasinKvPool::packed_row_bytes() const noexcept {
    if (!impl_ || !impl_->initialized) return 0u;
    return basinkv_packed_row_bytes(impl_->cfg.n_head_kv, impl_->cfg.head_dim, impl_->cfg.host_quant);
}

void BasinKvPool::export_rows_seq_packed(int32_t seq, int32_t layer, int32_t first, int32_t count,
                                         uint8_t* dst_host, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (count < 0) throw std::out_of_range("BasinKV: export_rows_packed negative count");
    if (count == 0) return;
    if (!dst_host) throw std::invalid_argument("BasinKV: null export_rows_packed destination");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    impl_->ensure_completed_tail_flushed(st, ms);
    if (first < 0 || first > st.seq_len || count > st.seq_len - first)
        throw std::out_of_range("BasinKV: export_rows_packed out of seq_len bounds");

    bck(gpu::stream_synchronize(ms), "export_rows_packed pre-sync");
    if (impl_->is_paged) impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
    const bool    is_wht4 = (impl_->cfg.host_quant == BasinHostQuant::kWhtInt4);
    const size_t  row_b = basinkv_packed_row_bytes(H, D, impl_->cfg.host_quant);
    const size_t  k_q_off  = 0u;
    const size_t  v_q_off  = static_cast<size_t>(H) * hd;
    const size_t  k_sc_off = 2u * static_cast<size_t>(H) * hd;
    const size_t  v_sc_off = k_sc_off + static_cast<size_t>(H) * sizeof(float);

    const int32_t end_row      = first + count;
    const int32_t flushed_rows = st.flushed_blks * B;
    const int32_t host_rows    = std::min(st.seq_len, std::max(flushed_rows, st.host_valid_rows));
    const int32_t host_end     = std::min(end_row, host_rows);
    int8_t* hk_base = impl_->cold_host_k(st);
    int8_t* hv_base = impl_->cold_host_v(st);
    float*  sk_base = impl_->cold_host_sk(st);
    float*  sv_base = impl_->cold_host_sv(st);

    for (int32_t log_row = first; log_row < host_end; ++log_row) {
        const int32_t r   = log_row - first;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        uint8_t* rp = dst_host + static_cast<size_t>(r) * row_b;
        for (int32_t h = 0; h < H; ++h) {
            size_t bidx = 0;
            if (!impl_->host_block_index(st, h, blk, bidx))
                throw std::logic_error("BasinKV: export_rows_packed missing physical block for logical block " +
                                       std::to_string(blk));
            const size_t ti = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
            std::memcpy(rp + k_q_off  + static_cast<size_t>(h) * hd, hk_base + ti * hd, hd);
            std::memcpy(rp + v_q_off  + static_cast<size_t>(h) * hd, hv_base + ti * hd, hd);
            std::memcpy(rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), sk_base + ti, sizeof(float));
            std::memcpy(rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), sv_base + ti, sizeof(float));
        }
    }

    if (end_row > host_rows) {
        const int32_t tail_begin = std::max(first, host_rows);
        const int32_t tail_cnt   = end_row - tail_begin;
        const int32_t tail_slot  = (st.seq_len <= W * B) ? st.flushed_blks : impl_->cfg.tail_slot();
        const size_t  row_elems  = static_cast<size_t>(H) * static_cast<size_t>(D);
        const size_t  src_row0   = static_cast<size_t>(tail_slot) * static_cast<size_t>(B) +
                                   static_cast<size_t>(tail_begin - flushed_rows);
        const size_t  n_halves   = static_cast<size_t>(tail_cnt) * row_elems;
        std::vector<uint16_t> hk(n_halves);
        std::vector<uint16_t> hv(n_halves);
        if (impl_->cfg.hot_is_q8()) {
            const size_t row_scales = row_elems >> 5;
            const size_t n_sc = static_cast<size_t>(tail_cnt) * row_scales;
            std::vector<int8_t>   qk(n_halves), qv(n_halves);
            std::vector<uint16_t> sk(n_sc), sv(n_sc);
            bck(gpu::memcpy_async(qk.data(), st.hot_k_q8 + src_row0 * row_elems, n_halves, gpu::kDeviceToHost, ms), "export_packed tail d2h k_q8");
            bck(gpu::memcpy_async(qv.data(), st.hot_v_q8 + src_row0 * row_elems, n_halves, gpu::kDeviceToHost, ms), "export_packed tail d2h v_q8");
            bck(gpu::memcpy_async(sk.data(), st.hot_k_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), gpu::kDeviceToHost, ms), "export_packed tail d2h ks");
            bck(gpu::memcpy_async(sv.data(), st.hot_v_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), gpu::kDeviceToHost, ms), "export_packed tail d2h vs");
            bck(gpu::stream_synchronize(ms), "export_packed tail q8 sync");
            basinkv_dequant_q8_rows_to_f16(qk.data(), sk.data(), tail_cnt, H, D, hk.data());
            basinkv_dequant_q8_rows_to_f16(qv.data(), sv.data(), tail_cnt, H, D, hv.data());
        } else {
            bck(gpu::memcpy_async(hk.data(), st.hot_k + src_row0 * row_elems, n_halves * sizeof(uint16_t),
                                  gpu::kDeviceToHost, ms), "export_packed tail d2h k");
            bck(gpu::memcpy_async(hv.data(), st.hot_v + src_row0 * row_elems, n_halves * sizeof(uint16_t),
                                  gpu::kDeviceToHost, ms), "export_packed tail d2h v");
            bck(gpu::stream_synchronize(ms), "export_packed tail sync");
        }

        for (int32_t t = 0; t < tail_cnt; ++t) {
            const int32_t r = (tail_begin + t) - first;
            uint8_t* rp = dst_host + static_cast<size_t>(r) * row_b;
            for (int32_t h = 0; h < H; ++h) {
                const uint16_t* k_src = hk.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                     static_cast<size_t>(h)) * static_cast<size_t>(D);
                const uint16_t* v_src = hv.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                     static_cast<size_t>(h)) * static_cast<size_t>(D);
                float sk = 0.0f, sv = 0.0f;
                if (is_wht4) {
                    basinkv_quantize_vec_f16_wht4(k_src, impl_->h_wht_signs.data(), D,
                                                  rp + k_q_off + static_cast<size_t>(h) * hd, &sk);
                    basinkv_quantize_vec_f16_wht4(v_src, impl_->h_wht_signs.data(), D,
                                                  rp + v_q_off + static_cast<size_t>(h) * hd, &sv);
                } else {
                    basinkv_quantize_vec_f16_int8(k_src, D,
                                                  reinterpret_cast<int8_t*>(rp + k_q_off + static_cast<size_t>(h) * hd), &sk);
                    basinkv_quantize_vec_f16_int8(v_src, D,
                                                  reinterpret_cast<int8_t*>(rp + v_q_off + static_cast<size_t>(h) * hd), &sv);
                }
                std::memcpy(rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), &sk, sizeof(float));
                std::memcpy(rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), &sv, sizeof(float));
            }
        }
    }
}
void BasinKvPool::export_rows_packed(int32_t layer, int32_t first, int32_t count,
                                     uint8_t* dst_host, void* main_stream) {
    export_rows_seq_packed(0, layer, first, count, dst_host, main_stream);
}

void BasinKvPool::import_rows_seq_packed(int32_t seq, int32_t layer, const uint8_t* src_host,
                                         int32_t first, int32_t count, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (count < 0) throw std::out_of_range("BasinKV: import_rows_packed negative count");
    if (count == 0) return;
    if (!src_host) throw std::invalid_argument("BasinKV: null import_rows_packed source");
    if (first < 0 || first > impl_->cfg.max_seq_len || count > impl_->cfg.max_seq_len - first)
        throw std::out_of_range("BasinKV: import_rows_packed exceeds max_seq_len");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    if (first > st.seq_len)
        throw std::invalid_argument("BasinKV: non-contiguous packed import (first > seq_len)");
    if (first < st.seq_len) {
        truncate_layer_seq(seq, layer, first, main_stream);
    } else {
        impl_->ensure_completed_tail_flushed(st, ms);
    }
    bck(gpu::stream_synchronize(ms), "import_rows_packed pre-sync");

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t row_elems = H * D;
    const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
    const bool    is_wht4 = (impl_->cfg.host_quant == BasinHostQuant::kWhtInt4);
    const size_t  row_b = basinkv_packed_row_bytes(H, D, impl_->cfg.host_quant);
    const size_t  k_q_off  = 0u;
    const size_t  v_q_off  = static_cast<size_t>(H) * hd;
    const size_t  k_sc_off = 2u * static_cast<size_t>(H) * hd;
    const size_t  v_sc_off = k_sc_off + static_cast<size_t>(H) * sizeof(float);

    const int32_t end_pos          = first + count;
    const int32_t start_blk        = first / B;
    const int32_t end_full_blks    = end_pos / B;
    const int32_t open_rem         = end_pos % B;
    const int32_t last_touched_blk = (end_pos - 1) / B;

    // Two-phase atomic upfront CoW preparation for all blocks touched by [first, end_pos).
    // Preserves surviving [0 .. first % B) prefix rows if CoW faulting a shared partial tail block.
    if (impl_->is_paged) {
        impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);
        int32_t need = 0;
        for (int32_t b = start_blk; b <= last_touched_blk; ++b) {
            const int32_t op = st.h_block_table[b];
            if (op < 0 || impl_->h_refcount[op] > 1) ++need;
        }
        if (need > 0) {
            auto lease = impl_->acquire_blocks_lease(need, ms);
            size_t li = 0;
            for (int32_t b = start_blk; b <= last_touched_blk; ++b) {
                const int32_t op = st.h_block_table[b];
                if (op < 0 || impl_->h_refcount[op] > 1) {
                    const int32_t np = lease.blocks[li++];
                    if (b == start_blk && op >= 0 && (first % B) > 0) {
                        const int32_t avail_prefix = std::min<int32_t>(first % B,
                            std::max<int32_t>(0, st.host_valid_rows - start_blk * B));
                        if (avail_prefix > 0) {
                            impl_->copy_phys_block_prefix_rows(op, np, avail_prefix);
                        }
                    }
                    st.h_block_table[b] = np;
                    if (op >= 0) impl_->decref_phys_block_synced(op);
                }
            }
            lease.committed = true;
        }
    }

    int8_t* hk_base = impl_->cold_host_k(st);
    int8_t* hv_base = impl_->cold_host_v(st);
    float*  sk_base = impl_->cold_host_sk(st);
    float*  sv_base = impl_->cold_host_sv(st);

    // Preserve any unsealed open-tail prefix [start_blk * B .. first) not yet in cold host KV
    if ((first % B) != 0) {
        const int32_t miss_begin = std::max(start_blk * B, st.host_valid_rows);
        const int32_t miss_cnt   = first - miss_begin;
        if (miss_cnt > 0) {
            const int32_t cur_tail_slot = (st.seq_len <= W * B) ? start_blk : impl_->cfg.tail_slot();
            const size_t  src_row0 = static_cast<size_t>(cur_tail_slot) * static_cast<size_t>(B) +
                                     static_cast<size_t>(miss_begin - start_blk * B);
            const size_t  n_halves = static_cast<size_t>(miss_cnt) * static_cast<size_t>(row_elems);
            std::vector<uint16_t> hk(n_halves);
            std::vector<uint16_t> hv(n_halves);
            if (impl_->cfg.hot_is_q8()) {
                const size_t row_scales = static_cast<size_t>(row_elems >> 5);
                const size_t n_sc = static_cast<size_t>(miss_cnt) * row_scales;
                std::vector<int8_t>   qk(n_halves), qv(n_halves);
                std::vector<uint16_t> sk(n_sc), sv(n_sc);
                bck(gpu::memcpy_async(qk.data(), st.hot_k_q8 + src_row0 * static_cast<size_t>(row_elems), n_halves, gpu::kDeviceToHost, ms), "import_packed prefix d2h k_q8");
                bck(gpu::memcpy_async(qv.data(), st.hot_v_q8 + src_row0 * static_cast<size_t>(row_elems), n_halves, gpu::kDeviceToHost, ms), "import_packed prefix d2h v_q8");
                bck(gpu::memcpy_async(sk.data(), st.hot_k_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), gpu::kDeviceToHost, ms), "import_packed prefix d2h ks");
                bck(gpu::memcpy_async(sv.data(), st.hot_v_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), gpu::kDeviceToHost, ms), "import_packed prefix d2h vs");
                bck(gpu::stream_synchronize(ms), "import_packed prefix q8 sync");
                basinkv_dequant_q8_rows_to_f16(qk.data(), sk.data(), miss_cnt, H, D, hk.data());
                basinkv_dequant_q8_rows_to_f16(qv.data(), sv.data(), miss_cnt, H, D, hv.data());
            } else {
                bck(gpu::memcpy_async(hk.data(), st.hot_k + src_row0 * static_cast<size_t>(row_elems),
                                      n_halves * sizeof(uint16_t), gpu::kDeviceToHost, ms), "import_packed prefix d2h k");
                bck(gpu::memcpy_async(hv.data(), st.hot_v + src_row0 * static_cast<size_t>(row_elems),
                                      n_halves * sizeof(uint16_t), gpu::kDeviceToHost, ms), "import_packed prefix d2h v");
                bck(gpu::stream_synchronize(ms), "import_packed prefix sync");
            }

            for (int32_t t = 0; t < miss_cnt; ++t) {
                const int32_t log_row = miss_begin + t;
                const int32_t off = log_row - start_blk * B;
                for (int32_t h = 0; h < H; ++h) {
                    const uint16_t* k_src = hk.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                         static_cast<size_t>(h)) * static_cast<size_t>(D);
                    const uint16_t* v_src = hv.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                         static_cast<size_t>(h)) * static_cast<size_t>(D);
                    size_t bidx = 0;
                    if (!impl_->host_block_index(st, h, start_blk, bidx))
                        throw std::logic_error("BasinKV: import_rows_packed missing start_blk");
                    const size_t ti = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
                    if (is_wht4) {
                        basinkv_quantize_vec_f16_wht4(k_src, impl_->h_wht_signs.data(), D,
                                                      reinterpret_cast<uint8_t*>(hk_base + ti * hd),
                                                      sk_base + ti);
                        basinkv_quantize_vec_f16_wht4(v_src, impl_->h_wht_signs.data(), D,
                                                      reinterpret_cast<uint8_t*>(hv_base + ti * hd),
                                                      sv_base + ti);
                    } else {
                        basinkv_quantize_vec_f16_int8(k_src, D, hk_base + ti * hd, sk_base + ti);
                        basinkv_quantize_vec_f16_int8(v_src, D, hv_base + ti * hd, sv_base + ti);
                    }
                }
            }
            st.host_valid_rows = first;
        }
    }

    // Scatter all `count` packed rows directly into cold host KV (zero double-quantization)
    for (int32_t r = 0; r < count; ++r) {
        const int32_t log_row = first + r;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const uint8_t* rp = src_host + static_cast<size_t>(r) * row_b;
        for (int32_t h = 0; h < H; ++h) {
            size_t bidx = 0;
            if (!impl_->host_block_index(st, h, blk, bidx))
                throw std::logic_error("BasinKV: import_rows_packed missing block " + std::to_string(blk));
            const size_t ti = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
            std::memcpy(hk_base + ti * hd, rp + k_q_off + static_cast<size_t>(h) * hd, hd);
            std::memcpy(hv_base + ti * hd, rp + v_q_off + static_cast<size_t>(h) * hd, hd);
            std::memcpy(sk_base + ti, rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
            std::memcpy(sv_base + ti, rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
        }
    }

    // Rebuild GPU block summary index (Quest or Sphere) for all newly completed blocks [start_blk .. end_full_blks)
    if (end_full_blks > start_blk && impl_->cfg.layer_has_summary(layer)) {
        const int32_t n_new_blks = end_full_blks - start_blk;
        const int32_t max_chunk_blks = std::max<int32_t>(1, 2048 / B);
        const int32_t chunk_blks = std::min<int32_t>(n_new_blks, max_chunk_blks);
        const size_t  chunk_rows = static_cast<size_t>(chunk_blks) * static_cast<size_t>(B);
        const size_t  f16_bytes  = chunk_rows * static_cast<size_t>(row_elems) * sizeof(uint16_t);
        const size_t  f32_bytes  = chunk_rows * static_cast<size_t>(row_elems) * sizeof(float);

        uint16_t *tmp_k_f16 = nullptr, *tmp_v_f16 = nullptr;
        float    *tmp_k_f32 = nullptr;
        try {
            bck(gpu::malloc_device(&tmp_k_f16, f16_bytes), "import_packed tmp_k_f16");
            bck(gpu::malloc_device(&tmp_v_f16, f16_bytes), "import_packed tmp_v_f16");
            bck(gpu::malloc_device(&tmp_k_f32, f32_bytes), "import_packed tmp_k_f32");
            for (int32_t blk = start_blk; blk < end_full_blks; blk += chunk_blks) {
                const int32_t nb = std::min(end_full_blks - blk, chunk_blks);
                const int32_t n_rows = nb * B;
                impl_->materialize_from_host_f16(st, blk * B, n_rows, tmp_k_f16, tmp_v_f16, ms);
                dispatch_f16_to_f32(tmp_k_f16, tmp_k_f32, static_cast<int64_t>(n_rows) * row_elems, ms);
                impl_->launch_seal_prefill_blocks(st, tmp_k_f32, nullptr, blk, nb, 0, ms, /*write_host=*/false);
            }
            bck(gpu::stream_synchronize(ms), "import_packed seal sync");
        } catch (...) {
            (void) gpu::stream_synchronize(ms);
            if (tmp_k_f32) gpu::free_device(tmp_k_f32);
            if (tmp_v_f16) gpu::free_device(tmp_v_f16);
            if (tmp_k_f16) gpu::free_device(tmp_k_f16);
            throw;
        }
        gpu::free_device(tmp_k_f32);
        gpu::free_device(tmp_v_f16);
        gpu::free_device(tmp_k_f16);
    }

    // Update GPU hot slab, page tables, tail extrema, and device scalars
    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (end_pos <= W * B) {
        // Case A: short context, 1:1 linear layout (preserve lossless [0 .. first) in hot slab)
        if (is_q8_hot) {
            impl_->materialize_from_host_to_hot_q8(st, first, count, first, ms);
            if (open_rem > 0) {
                dispatch_zero_q8_rows(st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                      end_pos, B - open_rem, row_elems, ms);
            }
        } else {
            const size_t dst_off = static_cast<size_t>(first) * static_cast<size_t>(row_elems);
            impl_->materialize_from_host_f16(st, first, count, st.hot_k + dst_off, st.hot_v + dst_off, ms);
            if (open_rem > 0) {
                dispatch_zero_f16_rows(st.hot_k, st.hot_v, end_pos, B - open_rem, row_elems, ms);
            }
        }
        const int32_t n_blks = (end_pos + B - 1) / B;
        std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
        std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
        std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t b = 0; b < n_blks; ++b) {
                g2c[static_cast<size_t>(h) * W + b] = b;
                c2g[static_cast<size_t>(h) * M + b] = b;
            }
        }
        bck(gpu::memcpy_async(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), gpu::kHostToDevice, ms), "import_packed short g2c");
        bck(gpu::memcpy_async(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), gpu::kHostToDevice, ms), "import_packed short c2g");
        bck(gpu::memcpy_async(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), gpu::kHostToDevice, ms), "import_packed short lrs");
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (end_pos - 1) / B;
            const int32_t valid_in_last = (open_rem > 0) ? open_rem : B;
            if (is_q8_hot) {
                dispatch_recompute_tail_extrema_q8(st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max,
                                                   H, B, D, last_blk, valid_in_last, ms);
            } else {
                dispatch_recompute_tail_extrema(st.hot_k, st.tail_k_min, st.tail_k_max,
                                                H, B, D, last_blk, valid_in_last, ms);
            }
        }
        dispatch_set_scalars(st.d_scalars, end_pos, st.step,
                             static_cast<long long>(end_pos - 1), ms);
        bck(gpu::stream_synchronize(ms), "import_packed short sync");
        st.seq_len = end_pos;
        st.flushed_blks = end_full_blks;
        st.host_valid_rows = end_pos;
    } else if (st.seq_len > W * B && (first % B) != 0 && start_blk == end_full_blks && open_rem > 0) {
        // Case B: intra-tail sparse extension without completing the open block
        const int32_t tslot = impl_->cfg.tail_slot();
        const int64_t dst_row0 = static_cast<int64_t>(tslot) * B + (first % B);
        if (is_q8_hot) {
            impl_->materialize_from_host_to_hot_q8(st, first, count, dst_row0, ms);
            dispatch_zero_q8_rows(st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                  static_cast<int64_t>(tslot) * B + open_rem,
                                  B - open_rem, row_elems, ms);
        } else {
            const size_t dst_off = static_cast<size_t>(dst_row0) * static_cast<size_t>(row_elems);
            impl_->materialize_from_host_f16(st, first, count, st.hot_k + dst_off, st.hot_v + dst_off, ms);
            dispatch_zero_f16_rows(st.hot_k, st.hot_v, static_cast<int64_t>(tslot) * B + open_rem,
                                   B - open_rem, row_elems, ms);
        }
        if (st.tail_k_min != nullptr) {
            if (is_q8_hot) {
                dispatch_recompute_tail_extrema_q8(st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max,
                                                   H, B, D, tslot, open_rem, ms);
            } else {
                dispatch_recompute_tail_extrema(st.hot_k, st.tail_k_min, st.tail_k_max,
                                                H, B, D, tslot, open_rem, ms);
            }
        }
        const long long eff = static_cast<long long>(W - 1) * B + (open_rem - 1);
        dispatch_set_scalars(st.d_scalars, end_pos, st.step, eff, ms);
        bck(gpu::stream_synchronize(ms), "import_packed intra-tail sync");
        st.seq_len = end_pos;
        st.host_valid_rows = end_pos;
    } else {
        // Case C: sparse steady state (including crossing W * B or advancing across a block boundary)
        const int32_t tslot = impl_->cfg.tail_slot();
        if (open_rem > 0) {
            if (is_q8_hot) {
                impl_->materialize_from_host_to_hot_q8(st, end_full_blks * B, open_rem,
                                                       static_cast<int64_t>(tslot) * B, ms);
            } else {
                const size_t dst_off = static_cast<size_t>(tslot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                impl_->materialize_from_host_f16(st, end_full_blks * B, open_rem,
                                                 st.hot_k + dst_off, st.hot_v + dst_off, ms);
            }
        }
        impl_->rebuild_hot_slab_for_len(slot, end_pos, /*preserve_sparse=*/true,
                                        (open_rem > 0) ? tslot : -1, ms);
        bck(gpu::stream_synchronize(ms), "import_packed sparse sync");
        st.host_valid_rows = end_pos;
    }
}
void BasinKvPool::import_rows_packed(int32_t layer, const uint8_t* src_host,
                                     int32_t first, int32_t count, void* main_stream) {
    import_rows_seq_packed(0, layer, src_host, first, count, main_stream);
}

// ---- Test & diagnostic helpers ----

void BasinKvPool::score_layer_seq_f32(int32_t seq, int32_t layer, const float* q_f32, float* scores_out_dev, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    impl_->sync_layer_if_dirty(slot, s);
    const LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const int32_t nb = (st.seq_len + impl_->cfg.block_size - 1) / impl_->cfg.block_size;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    impl_->launch_score(slot, q_f32, scores_out_dev, impl_->cfg.sink_blocks, elig_end, nullptr, s);
}
void BasinKvPool::score_layer_f32(int32_t layer, const float* q_f32, float* scores_out_dev, void* stream) {
    score_layer_seq_f32(0, layer, q_f32, scores_out_dev, stream);
}

void BasinKvPool::run_select_from_scores_seq(int32_t seq, int32_t layer, const float* scores_dev,
                                             int32_t elig_start, int32_t elig_end, int64_t step,
                                             int32_t cap_override, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : impl_->cfg.transfer_cap;
    impl_->launch_topk_evict_rebind(st, scores_dev, elig_start, elig_end, nullptr, nullptr, eff_cap, step, s);
}
void BasinKvPool::run_select_from_scores(int32_t layer, const float* scores_dev,
                                         int32_t elig_start, int32_t elig_end, int64_t step,
                                         int32_t cap_override, void* stream) {
    run_select_from_scores_seq(0, layer, scores_dev, elig_start, elig_end, step, cap_override, stream);
}

void BasinKvPool::read_page_tables_seq(int32_t seq, int32_t layer, std::vector<int32_t>& gpu_to_cpu,
                                       std::vector<int32_t>& cpu_to_gpu, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    gpu_to_cpu.resize(static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.resident_blocks());
    cpu_to_gpu.resize(static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks());
    bck(gpu::memcpy_async(gpu_to_cpu.data(), st.gpu_to_cpu, gpu_to_cpu.size() * sizeof(int32_t), gpu::kDeviceToHost, s), "read g2c");
    bck(gpu::memcpy_async(cpu_to_gpu.data(), st.cpu_to_gpu, cpu_to_gpu.size() * sizeof(int32_t), gpu::kDeviceToHost, s), "read c2g");
    bck(gpu::stream_synchronize(s), "read_page_tables sync");
}
void BasinKvPool::read_page_tables(int32_t layer, std::vector<int32_t>& gpu_to_cpu,
                                   std::vector<int32_t>& cpu_to_gpu, void* stream) {
    read_page_tables_seq(0, layer, gpu_to_cpu, cpu_to_gpu, stream);
}

void BasinKvPool::read_quest_index_seq(int32_t seq, int32_t layer, std::vector<int8_t>& k_min, std::vector<int8_t>& k_max,
                                       std::vector<float>& k_min_scale, std::vector<float>& k_max_scale, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (impl_->cfg.index_mode != BasinIndexMode::kQuestInt8)
        throw std::logic_error("BasinKV: read_quest_index called in non-Quest mode");
    if (!impl_->layers[static_cast<size_t>(slot)].idx_k_min)
        throw std::logic_error("BasinKV: read_quest_index on a layer without a block summary index");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const size_t hm = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks();
    k_min.resize(hm * impl_->cfg.head_dim);
    k_max.resize(hm * impl_->cfg.head_dim);
    k_min_scale.resize(hm);
    k_max_scale.resize(hm);
    bck(gpu::memcpy_async(k_min.data(), st.idx_k_min, k_min.size(), gpu::kDeviceToHost, s), "read idx_k_min");
    bck(gpu::memcpy_async(k_max.data(), st.idx_k_max, k_max.size(), gpu::kDeviceToHost, s), "read idx_k_max");
    bck(gpu::memcpy_async(k_min_scale.data(), st.idx_smin, hm * sizeof(float), gpu::kDeviceToHost, s), "read idx_smin");
    bck(gpu::memcpy_async(k_max_scale.data(), st.idx_smax, hm * sizeof(float), gpu::kDeviceToHost, s), "read idx_smax");
    bck(gpu::stream_synchronize(s), "read_quest_index sync");
}
void BasinKvPool::read_quest_index(int32_t layer, std::vector<int8_t>& k_min, std::vector<int8_t>& k_max,
                                   std::vector<float>& k_min_scale, std::vector<float>& k_max_scale, void* stream) {
    read_quest_index_seq(0, layer, k_min, k_max, k_min_scale, k_max_scale, stream);
}

void BasinKvPool::read_sphere_index_seq(int32_t seq, int32_t layer, std::vector<uint8_t>& packed, std::vector<float>& scale,
                                        std::vector<uint16_t>& radii_f16, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (impl_->cfg.index_mode != BasinIndexMode::kSphereInt4)
        throw std::logic_error("BasinKV: read_sphere_index called in non-Sphere mode");
    if (!impl_->layers[static_cast<size_t>(slot)].sphere_packed)
        throw std::logic_error("BasinKV: read_sphere_index on a layer without a block summary index");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const size_t hm = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks();
    packed.resize(hm * (impl_->cfg.head_dim / 2));
    scale.resize(hm);
    radii_f16.resize(hm * 2);
    bck(gpu::memcpy_async(packed.data(), st.sphere_packed, packed.size(), gpu::kDeviceToHost, s), "read sphere_packed");
    bck(gpu::memcpy_async(scale.data(), st.sphere_scale, hm * sizeof(float), gpu::kDeviceToHost, s), "read sphere_scale");
    bck(gpu::memcpy_async(radii_f16.data(), st.sphere_radii, hm * 2 * sizeof(uint16_t), gpu::kDeviceToHost, s), "read sphere_radii");
    bck(gpu::stream_synchronize(s), "read_sphere_index sync");
}
void BasinKvPool::read_sphere_index(int32_t layer, std::vector<uint8_t>& packed, std::vector<float>& scale,
                                    std::vector<uint16_t>& radii_f16, void* stream) {
    read_sphere_index_seq(0, layer, packed, scale, radii_f16, stream);
}

uint64_t BasinKvPool::read_admitted_count_seq(int32_t seq, int32_t layer, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    uint64_t val = 0;
    bck(gpu::memcpy_async(&val, impl_->layers[static_cast<size_t>(slot)].admitted_counter,
                          sizeof(uint64_t), gpu::kDeviceToHost, s), "read admitted_counter");
    bck(gpu::stream_synchronize(s), "read_admitted_count sync");
    return val;
}
uint64_t BasinKvPool::read_admitted_count(int32_t layer, void* stream) {
    return read_admitted_count_seq(0, layer, stream);
}

// ---- Direct CoW Shared-Prefix Snapshot API ----

uint64_t BasinKvPool::capture_prefix_cow(int32_t src_seq, int32_t prefix_len, void* main_stream) {
    impl_->validate_seq(src_seq);
    if (!impl_->is_paged) return 0;
    if (prefix_len <= 0 || prefix_len > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: capture_prefix_cow prefix_len out of range");

    ScopedDevice dev(impl_->cfg.device_id);
    const gpu::Stream ms = to_stream(main_stream);
    impl_->sync_seqs_if_dirty(&src_seq, 1, ms);
    impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);

    const int32_t L = impl_->cfg.n_layers;
    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const bool is_sphere = (impl_->cfg.index_mode == BasinIndexMode::kSphereInt4);
    const size_t row_elems = static_cast<size_t>(H) * static_cast<size_t>(D);

    BasinPrefixSnapshot snap;
    snap.prefix_len = prefix_len;
    snap.layer_len.assign(static_cast<size_t>(L), 0);
    snap.phys_blocks.resize(static_cast<size_t>(L));
    snap.open_tail_k.resize(static_cast<size_t>(L));
    snap.open_tail_v.resize(static_cast<size_t>(L));
    if (is_sphere) {
        snap.sp_packed.resize(static_cast<size_t>(L));
        snap.sp_scale.resize(static_cast<size_t>(L));
        snap.sp_radii.resize(static_cast<size_t>(L));
    } else {
        snap.q_kmin.resize(static_cast<size_t>(L));
        snap.q_kmax.resize(static_cast<size_t>(L));
        snap.q_smin.resize(static_cast<size_t>(L));
        snap.q_smax.resize(static_cast<size_t>(L));
    }

    // Build snapshot entirely before committing refcount increments (zero leak on exception).
    for (int32_t l = 0; l < L; ++l) {
        wait_layer_ready_seq(src_seq, l, main_stream);
        const int32_t slot = impl_->slot_index(src_seq, l);
        LayerState& st = impl_->layers[static_cast<size_t>(slot)];
        impl_->ensure_completed_tail_flushed(st, ms);

        const int32_t eff_len = std::min(st.seq_len, prefix_len);
        snap.layer_len[static_cast<size_t>(l)] = eff_len;
        if (eff_len <= 0) continue;

        const int32_t full_blks = eff_len / B;
        const int32_t open_rem  = eff_len % B;

        if (full_blks > 0) {
            snap.phys_blocks[static_cast<size_t>(l)].resize(static_cast<size_t>(full_blks), -1);
            for (int32_t b = 0; b < full_blks; ++b) {
                const int32_t phys = st.h_block_table[b];
                if (phys < 0 || phys >= impl_->pool_cap)
                    throw std::logic_error("BasinKV: capture_prefix_cow missing physical block " + std::to_string(b));
                snap.phys_blocks[static_cast<size_t>(l)][static_cast<size_t>(b)] = phys;
            }
            if (impl_->cfg.layer_has_summary(l)) {
                const size_t fb = static_cast<size_t>(full_blks);
                if (is_sphere) {
                    const size_t pd = static_cast<size_t>(D / 2);
                    auto& pk = snap.sp_packed[static_cast<size_t>(l)];
                    auto& sc = snap.sp_scale[static_cast<size_t>(l)];
                    auto& rd = snap.sp_radii[static_cast<size_t>(l)];
                    pk.resize(static_cast<size_t>(H) * fb * pd);
                    sc.resize(static_cast<size_t>(H) * fb);
                    rd.resize(static_cast<size_t>(H) * fb * 2u);
                    for (int32_t h = 0; h < H; ++h) {
                        const size_t src_hm = static_cast<size_t>(h) * static_cast<size_t>(M);
                        const size_t dst_hf = static_cast<size_t>(h) * fb;
                        bck(gpu::memcpy_async(pk.data() + dst_hf * pd, st.sphere_packed + src_hm * pd,
                                              fb * pd, gpu::kDeviceToHost, ms), "cow cap sp_packed");
                        bck(gpu::memcpy_async(sc.data() + dst_hf, st.sphere_scale + src_hm,
                                              fb * sizeof(float), gpu::kDeviceToHost, ms), "cow cap sp_scale");
                        bck(gpu::memcpy_async(rd.data() + dst_hf * 2u, st.sphere_radii + src_hm * 2u,
                                              fb * 2u * sizeof(uint16_t), gpu::kDeviceToHost, ms), "cow cap sp_radii");
                    }
                    snap.index_bytes += pk.size() + sc.size() * sizeof(float) + rd.size() * sizeof(uint16_t);
                } else {
                    auto& mn  = snap.q_kmin[static_cast<size_t>(l)];
                    auto& mx  = snap.q_kmax[static_cast<size_t>(l)];
                    auto& smn = snap.q_smin[static_cast<size_t>(l)];
                    auto& smx = snap.q_smax[static_cast<size_t>(l)];
                    mn.resize(static_cast<size_t>(H) * fb * static_cast<size_t>(D));
                    mx.resize(static_cast<size_t>(H) * fb * static_cast<size_t>(D));
                    smn.resize(static_cast<size_t>(H) * fb);
                    smx.resize(static_cast<size_t>(H) * fb);
                    for (int32_t h = 0; h < H; ++h) {
                        const size_t src_hm = static_cast<size_t>(h) * static_cast<size_t>(M);
                        const size_t dst_hf = static_cast<size_t>(h) * fb;
                        bck(gpu::memcpy_async(mn.data() + dst_hf * static_cast<size_t>(D),
                                              st.idx_k_min + src_hm * static_cast<size_t>(D),
                                              fb * static_cast<size_t>(D), gpu::kDeviceToHost, ms), "cow cap q_kmin");
                        bck(gpu::memcpy_async(mx.data() + dst_hf * static_cast<size_t>(D),
                                              st.idx_k_max + src_hm * static_cast<size_t>(D),
                                              fb * static_cast<size_t>(D), gpu::kDeviceToHost, ms), "cow cap q_kmax");
                        bck(gpu::memcpy_async(smn.data() + dst_hf, st.idx_smin + src_hm,
                                              fb * sizeof(float), gpu::kDeviceToHost, ms), "cow cap q_smin");
                        bck(gpu::memcpy_async(smx.data() + dst_hf, st.idx_smax + src_hm,
                                              fb * sizeof(float), gpu::kDeviceToHost, ms), "cow cap q_smax");
                    }
                    snap.index_bytes += mn.size() + mx.size() + smn.size() * sizeof(float) + smx.size() * sizeof(float);
                }
            }
        }

        if (open_rem > 0) {
            const size_t n_halves = static_cast<size_t>(open_rem) * row_elems;
            snap.open_tail_k[static_cast<size_t>(l)].resize(n_halves);
            snap.open_tail_v[static_cast<size_t>(l)].resize(n_halves);
            if (full_blks < st.flushed_blks) {
                // Prefix ends inside an already-sealed block: materialize <= B-1 rows to FP16.
                export_rows_seq_f16(src_seq, l, full_blks * B, open_rem,
                                    snap.open_tail_k[static_cast<size_t>(l)].data(),
                                    snap.open_tail_v[static_cast<size_t>(l)].data(), main_stream);
            } else {
                const int32_t tslot = (st.seq_len <= W * B) ? full_blks : impl_->cfg.tail_slot();
                const size_t src_off = static_cast<size_t>(tslot) * static_cast<size_t>(B) * row_elems;
                if (impl_->cfg.hot_is_q8()) {
                    const size_t row_scales = row_elems >> 5;
                    const size_t sc_off = static_cast<size_t>(tslot) * static_cast<size_t>(B) * row_scales;
                    const size_t n_sc = static_cast<size_t>(open_rem) * row_scales;
                    std::vector<int8_t>   qk(n_halves), qv(n_halves);
                    std::vector<uint16_t> sk(n_sc), sv(n_sc);
                    bck(gpu::memcpy_async(qk.data(), st.hot_k_q8 + src_off, n_halves, gpu::kDeviceToHost, ms), "cow cap tail k_q8");
                    bck(gpu::memcpy_async(qv.data(), st.hot_v_q8 + src_off, n_halves, gpu::kDeviceToHost, ms), "cow cap tail v_q8");
                    bck(gpu::memcpy_async(sk.data(), st.hot_k_scale + sc_off, n_sc * sizeof(uint16_t), gpu::kDeviceToHost, ms), "cow cap tail ks");
                    bck(gpu::memcpy_async(sv.data(), st.hot_v_scale + sc_off, n_sc * sizeof(uint16_t), gpu::kDeviceToHost, ms), "cow cap tail vs");
                    bck(gpu::stream_synchronize(ms), "cow cap tail q8 sync");
                    basinkv_dequant_q8_rows_to_f16(qk.data(), sk.data(), open_rem, H, D,
                                                   snap.open_tail_k[static_cast<size_t>(l)].data());
                    basinkv_dequant_q8_rows_to_f16(qv.data(), sv.data(), open_rem, H, D,
                                                   snap.open_tail_v[static_cast<size_t>(l)].data());
                } else {
                    bck(gpu::memcpy_async(snap.open_tail_k[static_cast<size_t>(l)].data(),
                                          st.hot_k + src_off, n_halves * sizeof(uint16_t),
                                          gpu::kDeviceToHost, ms), "cow cap tail k");
                    bck(gpu::memcpy_async(snap.open_tail_v[static_cast<size_t>(l)].data(),
                                          st.hot_v + src_off, n_halves * sizeof(uint16_t),
                                          gpu::kDeviceToHost, ms), "cow cap tail v");
                }
            }
            snap.index_bytes += 2u * n_halves * sizeof(uint16_t);
        }
    }
    bck(gpu::stream_synchronize(ms), "capture_prefix_cow sync");

    // Atomic no-throw commit: bump refcounts & insert snapshot.
    const uint64_t id = ++impl_->next_prefix_id;
    snap.id = id;
    snap.lru_tick = ++impl_->prefix_lru_clock;
    for (const auto& layer_blks : snap.phys_blocks) {
        for (int32_t phys : layer_blks) {
            if (phys >= 0) impl_->incref_phys_block_synced(phys);
        }
    }
    impl_->prefix_snapshots.emplace(id, std::move(snap));
    return id;
}

bool BasinKvPool::mount_prefix_cow(uint64_t snapshot_id, int32_t dst_seq, int32_t target_len, void* main_stream) {
    impl_->validate_seq(dst_seq);
    if (!impl_->is_paged || snapshot_id == 0) return false;
    auto it = impl_->prefix_snapshots.find(snapshot_id);
    if (it == impl_->prefix_snapshots.end()) return false;

    BasinPrefixSnapshot& snap = it->second;
    snap.lru_tick = ++impl_->prefix_lru_clock;

    ScopedDevice dev(impl_->cfg.device_id);
    const gpu::Stream ms = to_stream(main_stream);
    impl_->sync_seqs_if_dirty(&dst_seq, 1, ms);
    impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);

    const int32_t L = impl_->cfg.n_layers;
    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const bool is_sphere = (impl_->cfg.index_mode == BasinIndexMode::kSphereInt4);
    const size_t row_elems = static_cast<size_t>(H) * static_cast<size_t>(D);

    for (int32_t l = 0; l < L; ++l) {
        wait_layer_ready_seq(dst_seq, l, main_stream);
        const int32_t dst_slot = impl_->slot_index(dst_seq, l);
        LayerState& dst = impl_->layers[static_cast<size_t>(dst_slot)];

        const int32_t snap_len = snap.layer_len[static_cast<size_t>(l)];
        const int32_t eff_len  = (target_len >= 0) ? std::min(target_len, snap_len) : snap_len;
        if (eff_len <= 0) {
            reset_layer_seq(dst_seq, l, main_stream);
            continue;
        }

        const int32_t full_blks = eff_len / B;
        const int32_t open_rem  = eff_len % B;
        const int32_t target_tail_slot = (eff_len <= W * B) ? full_blks : impl_->cfg.tail_slot();

        // Release dst's old physical blocks, then mount snap's shared blocks (zero allocs!).
        impl_->release_block_table_range(dst, 0, M, ms);
        const auto& src_blks = snap.phys_blocks[static_cast<size_t>(l)];
        for (int32_t b = 0; b < full_blks; ++b) {
            const int32_t phys = src_blks[static_cast<size_t>(b)];
            dst.h_block_table[b] = phys;
            impl_->incref_phys_block_synced(phys);
        }

        // Restore compact GPU index for [0..full_blks-1] directly (zero GPU dequant/rebuild).
        if (full_blks > 0 && impl_->cfg.layer_has_summary(l)) {
            const size_t fb = static_cast<size_t>(full_blks);
            const size_t snap_fb = src_blks.size();
            if (is_sphere) {
                const size_t pd = static_cast<size_t>(D / 2);
                const auto& pk = snap.sp_packed[static_cast<size_t>(l)];
                const auto& sc = snap.sp_scale[static_cast<size_t>(l)];
                const auto& rd = snap.sp_radii[static_cast<size_t>(l)];
                for (int32_t h = 0; h < H; ++h) {
                    const size_t dst_hm = static_cast<size_t>(h) * static_cast<size_t>(M);
                    const size_t src_hf = static_cast<size_t>(h) * snap_fb;
                    bck(gpu::memcpy_async(dst.sphere_packed + dst_hm * pd, pk.data() + src_hf * pd,
                                          fb * pd, gpu::kHostToDevice, ms), "cow mount sp_packed");
                    bck(gpu::memcpy_async(dst.sphere_scale + dst_hm, sc.data() + src_hf,
                                          fb * sizeof(float), gpu::kHostToDevice, ms), "cow mount sp_scale");
                    bck(gpu::memcpy_async(dst.sphere_radii + dst_hm * 2u, rd.data() + src_hf * 2u,
                                          fb * 2u * sizeof(uint16_t), gpu::kHostToDevice, ms), "cow mount sp_radii");
                }
            } else {
                const auto& mn  = snap.q_kmin[static_cast<size_t>(l)];
                const auto& mx  = snap.q_kmax[static_cast<size_t>(l)];
                const auto& smn = snap.q_smin[static_cast<size_t>(l)];
                const auto& smx = snap.q_smax[static_cast<size_t>(l)];
                for (int32_t h = 0; h < H; ++h) {
                    const size_t dst_hm = static_cast<size_t>(h) * static_cast<size_t>(M);
                    const size_t src_hf = static_cast<size_t>(h) * snap_fb;
                    bck(gpu::memcpy_async(dst.idx_k_min + dst_hm * static_cast<size_t>(D),
                                          mn.data() + src_hf * static_cast<size_t>(D),
                                          fb * static_cast<size_t>(D), gpu::kHostToDevice, ms), "cow mount q_kmin");
                    bck(gpu::memcpy_async(dst.idx_k_max + dst_hm * static_cast<size_t>(D),
                                          mx.data() + src_hf * static_cast<size_t>(D),
                                          fb * static_cast<size_t>(D), gpu::kHostToDevice, ms), "cow mount q_kmax");
                    bck(gpu::memcpy_async(dst.idx_smin + dst_hm, smn.data() + src_hf,
                                          fb * sizeof(float), gpu::kHostToDevice, ms), "cow mount q_smin");
                    bck(gpu::memcpy_async(dst.idx_smax + dst_hm, smx.data() + src_hf,
                                          fb * sizeof(float), gpu::kHostToDevice, ms), "cow mount q_smax");
                }
            }
        }

        // Restore <= B-1 open-tail rows into target_tail_slot before rebuilding hot slab.
        if (open_rem > 0) {
            const size_t dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * row_elems;
            if (full_blks < static_cast<int32_t>(src_blks.size())) {
                // Intermediate checkpoint inside a full block of the snapshot: borrow phys temporarily.
                dst.h_block_table[full_blks] = src_blks[static_cast<size_t>(full_blks)];
                if (impl_->cfg.hot_is_q8()) {
                    impl_->materialize_from_host_to_hot_q8(dst, full_blks * B, open_rem,
                                                           static_cast<int64_t>(target_tail_slot) * B, ms);
                } else {
                    impl_->materialize_from_host_f16(dst, full_blks * B, open_rem,
                                                     dst.hot_k + dst_off, dst.hot_v + dst_off, ms);
                    bck(gpu::stream_synchronize(ms), "cow mount partial tail sync");
                }
                dst.h_block_table[full_blks] = -1;
            } else if (impl_->cfg.hot_is_q8()) {
                const size_t row_scales = row_elems >> 5;
                const size_t n_c = static_cast<size_t>(open_rem) * row_elems;
                const size_t n_s = static_cast<size_t>(open_rem) * row_scales;
                const size_t sc_dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * row_scales;
                std::vector<int8_t>   qk(n_c), qv(n_c);
                std::vector<uint16_t> sk(n_s), sv(n_s);
                basinkv_quantize_f16_rows_to_q8(snap.open_tail_k[static_cast<size_t>(l)].data(),
                                                open_rem, H, D, qk.data(), sk.data());
                basinkv_quantize_f16_rows_to_q8(snap.open_tail_v[static_cast<size_t>(l)].data(),
                                                open_rem, H, D, qv.data(), sv.data());
                bck(gpu::memcpy_async(dst.hot_k_q8 + dst_off, qk.data(), n_c, gpu::kHostToDevice, ms), "cow mount tail k_q8");
                bck(gpu::memcpy_async(dst.hot_v_q8 + dst_off, qv.data(), n_c, gpu::kHostToDevice, ms), "cow mount tail v_q8");
                bck(gpu::memcpy_async(dst.hot_k_scale + sc_dst_off, sk.data(), n_s * sizeof(uint16_t), gpu::kHostToDevice, ms), "cow mount tail ks");
                bck(gpu::memcpy_async(dst.hot_v_scale + sc_dst_off, sv.data(), n_s * sizeof(uint16_t), gpu::kHostToDevice, ms), "cow mount tail vs");
                bck(gpu::stream_synchronize(ms), "cow mount tail q8 sync");
            } else {
                const size_t n_halves = static_cast<size_t>(open_rem) * row_elems;
                bck(gpu::memcpy_async(dst.hot_k + dst_off, snap.open_tail_k[static_cast<size_t>(l)].data(),
                                      n_halves * sizeof(uint16_t), gpu::kHostToDevice, ms), "cow mount tail k");
                bck(gpu::memcpy_async(dst.hot_v + dst_off, snap.open_tail_v[static_cast<size_t>(l)].data(),
                                      n_halves * sizeof(uint16_t), gpu::kHostToDevice, ms), "cow mount tail v");
            }
        }

        dst.step = 0;
        bck(gpu::memset_async(dst.admitted_counter, 0, sizeof(uint64_t), ms), "cow mount reset admitted");
        impl_->rebuild_hot_slab_for_len(dst_slot, eff_len, /*preserve_sparse=*/false,
                                        open_rem > 0 ? target_tail_slot : -1, ms);
        dst.host_valid_rows = full_blks * B;
        dst.device_state_dirty = false;
    }
    return true;
}

bool BasinKvPool::has_prefix_cow(uint64_t snapshot_id) const noexcept {
    if (!impl_ || !impl_->is_paged || snapshot_id == 0) return false;
    return impl_->prefix_snapshots.find(snapshot_id) != impl_->prefix_snapshots.end();
}

size_t BasinKvPool::prefix_cow_index_bytes(uint64_t snapshot_id) const noexcept {
    if (!impl_ || !impl_->is_paged || snapshot_id == 0) return 0u;
    auto it = impl_->prefix_snapshots.find(snapshot_id);
    return it != impl_->prefix_snapshots.end() ? it->second.index_bytes : 0u;
}

void BasinKvPool::release_prefix_cow(uint64_t snapshot_id, void* main_stream) {
    if (!impl_ || !impl_->initialized || !impl_->is_paged || snapshot_id == 0) return;
    auto it = impl_->prefix_snapshots.find(snapshot_id);
    if (it == impl_->prefix_snapshots.end()) return;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_pool_if_dirty(to_stream(main_stream), /*throw_on_oom=*/false);
    for (const auto& layer_blks : it->second.phys_blocks) {
        for (int32_t phys : layer_blks) {
            if (phys >= 0) impl_->decref_phys_block_synced(phys);
        }
    }
    impl_->prefix_snapshots.erase(it);
}

bool BasinKvPool::evict_lru_prefix_cow(void* main_stream) {
    if (!impl_ || !impl_->initialized || !impl_->is_paged) return false;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_pool_if_dirty(to_stream(main_stream), /*throw_on_oom=*/false);
    return impl_->evict_lru_prefix_cow_synced();
}

BasinKvPool::PoolAccounting BasinKvPool::verify_pool_accounting(void* main_stream) {
    PoolAccounting acc;
    if (!impl_ || !impl_->initialized || !impl_->is_paged) {
        acc.consistent = true;
        return acc;
    }
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    if (ms) bck(gpu::stream_synchronize(ms), "verify_pool_accounting(stream)");
    else    bck(gpu::device_synchronize(), "verify_pool_accounting(device)");
    impl_->pool_gpu_dirty = false;

    const int32_t P = impl_->pool_cap;
    const int32_t M = impl_->cfg.max_blocks();
    acc.capacity = P;
    acc.free_blocks = *impl_->h_free_top;
    acc.oom_flag = (*impl_->h_pool_oom != 0);
    acc.live_prefixes = static_cast<int32_t>(impl_->prefix_snapshots.size());
    impl_->approx_free_blocks = acc.free_blocks;

    bool ok = (acc.free_blocks >= 0 && acc.free_blocks <= P);
    std::vector<int32_t> expected_ref(static_cast<size_t>(P), 0);
    for (const auto& st : impl_->layers) {
        for (int32_t b = 0; b < M; ++b) {
            const int32_t phys = st.h_block_table[b];
            if (phys == -1) continue;
            if (phys < 0 || phys >= P) { ok = false; continue; }
            ++expected_ref[static_cast<size_t>(phys)];
            ++acc.seq_refs;
        }
    }
    for (const auto& [id, snap] : impl_->prefix_snapshots) {
        (void) id;
        for (const auto& lblks : snap.phys_blocks) {
            for (int32_t phys : lblks) {
                if (phys < 0 || phys >= P) { ok = false; continue; }
                ++expected_ref[static_cast<size_t>(phys)];
                ++acc.prefix_refs;
            }
        }
    }
    std::vector<uint8_t> in_free(static_cast<size_t>(P), 0);
    if (acc.free_blocks >= 0 && acc.free_blocks <= P) {
        for (int32_t i = 0; i < acc.free_blocks; ++i) {
            const int32_t phys = impl_->h_free_stack[i];
            if (phys < 0 || phys >= P || in_free[static_cast<size_t>(phys)]) {
                ok = false;
            } else {
                in_free[static_cast<size_t>(phys)] = 1;
            }
        }
    }
    for (int32_t p = 0; p < P; ++p) {
        const int32_t rc = impl_->h_refcount[p];
        if (rc != expected_ref[static_cast<size_t>(p)]) ok = false;
        if (rc > 0) {
            ++acc.used_blocks;
            acc.total_refs += rc;
            if (in_free[static_cast<size_t>(p)]) ok = false;
        } else if (rc == 0) {
            if (!in_free[static_cast<size_t>(p)]) ok = false;
        } else {
            ok = false;
        }
    }
    if (acc.free_blocks + acc.used_blocks != P) ok = false;
    acc.consistent = ok;
    return acc;
}

void BasinKvPool::read_block_table_seq(int32_t seq, int32_t layer, std::vector<int32_t>& block_table,
                                       void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    const int32_t M = impl_->cfg.max_blocks();
    block_table.assign(static_cast<size_t>(M), -1);
    if (!impl_->is_paged) return;
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    if (ms) bck(gpu::stream_synchronize(ms), "read_block_table sync");
    else    bck(gpu::device_synchronize(), "read_block_table dev sync");
    impl_->pool_gpu_dirty = false;
    const LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    std::memcpy(block_table.data(), st.h_block_table, static_cast<size_t>(M) * sizeof(int32_t));
}

}  // namespace strata::poly
