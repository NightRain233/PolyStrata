// metal/src/poly/basinkv.cpp - Native Apple Silicon Metal implementation of BasinKV sparse KV
// offload & lookahead prefetch for strata-poly (UMA zero-copy + non-UVA staged fallback,
// Quest INT8 & SphereIndex INT4 indices, INT8 & WHT-INT4 host KV, Metal-graph-capturable decode).
#include "basinkv.hpp"
#include "launch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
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

struct ResBuilder {
    const void* ptrs[24]{};
    gpu::metal::Access modes[24]{};
    size_t count = 0;

    void add(const void* p, gpu::metal::Access m) {
        if (!p) return;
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

void dispatch_set_scalars(int32_t* d_seq_len, int32_t seq_val,
                          int64_t* d_step, int64_t step_val,
                          long long* d_eff_pos, long long eff_val,
                          gpu::Stream stream) {
    BasinArgs a;
    a.p[0] = d_seq_len;
    a.p[1] = d_step;
    a.p[2] = d_eff_pos;
    a.n[0] = seq_val;
    a.i64[0] = step_val;
    a.i64[1] = static_cast<int64_t>(eff_val);
    ResBuilder rb;
    rb.add(d_seq_len, gpu::metal::Access::W);
    rb.add(d_step, gpu::metal::Access::W);
    rb.add(d_eff_pos, gpu::metal::Access::W);
    run_kernel("bkv_set_scalars", a, stream, {1, 1, 1}, 1, rb);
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

    // Device scalars for Metal-graph-safe decode
    int32_t*   d_seq_len = nullptr;
    int64_t*   d_step    = nullptr;
    long long* d_eff_pos = nullptr;

    // Page tables & transfer plan
    int32_t*  gpu_to_cpu         = nullptr; // [H_kv, W]
    int32_t*  cpu_to_gpu         = nullptr; // [H_kv, M]
    int64_t*  last_selected_step = nullptr; // [H_kv, W]
    int32_t*  src_cpu_blocks     = nullptr; // [H_kv, plan_cap]
    int32_t*  dst_gpu_slots      = nullptr; // [H_kv, plan_cap]
    uint8_t*  admit_valid        = nullptr; // [H_kv, plan_cap]
    uint64_t* admitted_counter   = nullptr; // [1]
    float*    q_staging          = nullptr; // [H_q, D]
    float*    ext_scores         = nullptr; // [H_kv, M] per-layer external scores (--basinkv-qsa)

    int32_t seq_len            = 0;
    int32_t flushed_blks       = 0;
    int32_t host_valid_rows    = 0;
    int64_t step               = 0;
    bool    device_state_dirty = false;
};

}  // namespace

struct BasinKvPool::Impl {
    BasinKvConfig cfg{};
    bool initialized = false;
    bool use_uva     = false;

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

    std::vector<LayerState> layers;

    void validate_layer(int32_t l) const {
        if (!initialized) throw std::logic_error("BasinKV: pool not initialized");
        if (l < 0 || l >= cfg.n_layers) throw std::out_of_range("BasinKV: layer index out of range");
    }

    bool any_dirty_layers() const noexcept {
        for (const LayerState& st : layers) {
            if (st.device_state_dirty) return true;
        }
        return false;
    }

    void commit_synced_scalars(LayerState& st, int32_t new_seq_len, int64_t new_step) const noexcept {
        const int32_t prev_seq_len = st.seq_len;
        st.seq_len = new_seq_len;
        st.step = new_step;
        if (st.seq_len <= 0) {
            st.flushed_blks = 0;
            st.host_valid_rows = 0;
        } else {
            const int32_t lazy_flushed = (st.seq_len - 1) / cfg.block_size;
            st.flushed_blks = std::min(st.seq_len / cfg.block_size, std::max(st.flushed_blks, lazy_flushed));
            const int32_t min_valid = st.flushed_blks * cfg.block_size;
            // Preserve imported open-tail host_valid_rows when a layer's seq_len did not change during graph replay.
            st.host_valid_rows = (st.seq_len == prev_seq_len)
                                     ? std::min(st.seq_len, std::max(st.host_valid_rows, min_valid))
                                     : min_valid;
        }
        st.device_state_dirty = false;
    }

    void read_dirty_scalars_after_sync(gpu::Stream stream) {
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            LayerState& st = layers[static_cast<size_t>(l)];
            if (!st.device_state_dirty) continue;
            int32_t new_seq_len = 0;
            int64_t new_step = 0;
            bck(gpu::memcpy_async(&new_seq_len, st.d_seq_len, sizeof(int32_t), gpu::kDeviceToHost, stream),
                "sync d_seq_len");
            bck(gpu::memcpy_async(&new_step, st.d_step, sizeof(int64_t), gpu::kDeviceToHost, stream),
                "sync d_step");
            commit_synced_scalars(st, new_seq_len, new_step);
        }
    }

    void sync_all_if_dirty(gpu::Stream stream) {
        if (!any_dirty_layers()) return;
        if (stream) bck(gpu::stream_synchronize(stream), "sync_all_if_dirty(stream)");
        else        bck(gpu::device_synchronize(), "sync_all_if_dirty(device)");
        read_dirty_scalars_after_sync(stream);
    }

    void sync_layer_if_dirty(int32_t l, gpu::Stream stream) {
        if (!layers[static_cast<size_t>(l)].device_state_dirty) return;
        sync_all_if_dirty(stream);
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
                                  const long long* d_pos_ptr, const int32_t* d_seq_len_ptr,
                                  const int64_t* d_step_ptr, gpu::Stream stream) {
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const bool is_q8_hot = cfg.hot_is_q8();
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
        if (is_q8_hot) {
            a.p[16] = st.hot_k_scale;
            a.p[17] = st.hot_v_scale;
            a.p[18] = d_pos_ptr ? static_cast<const void*>(d_pos_ptr) : static_cast<const void*>(d_seq_len_ptr);
            a.p[19] = d_step_ptr;
        } else {
            a.p[16] = d_pos_ptr;
            a.p[17] = d_seq_len_ptr;
            a.p[18] = d_step_ptr;
        }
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
        a.n[14] = (is_q8_hot && d_pos_ptr != nullptr) ? 1 : 0;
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
        if (is_q8_hot) {
            if (d_pos_ptr) rb.add(d_pos_ptr, gpu::metal::Access::R);
            else rb.add(d_seq_len_ptr, gpu::metal::Access::R);
        } else {
            rb.add(d_pos_ptr, gpu::metal::Access::R);
            rb.add(d_seq_len_ptr, gpu::metal::Access::R);
        }
        rb.add(d_step_ptr, gpu::metal::Access::R);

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
        a.p[10] = st.d_seq_len;
        a.p[11] = d_step_ptr;
        a.p[12] = st.d_eff_pos;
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
        rb.add(st.d_seq_len, gpu::metal::Access::RW);
        rb.add(d_step_ptr, gpu::metal::Access::R);
        rb.add(st.d_eff_pos, gpu::metal::Access::W);
        run_kernel(is_q8_hot ? "bkv_append_decode_token_q8" : "bkv_append_decode_token",
                   a, stream, {1, 1, 1}, 256, rb);
    }

    void launch_score(int32_t l, const float* q_dev, float* out_dev,
                      int32_t elig_start, int32_t elig_end, const int32_t* d_seq_len_ptr,
                      gpu::Stream stream) {
        LayerState& st = layers[static_cast<size_t>(l)];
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
        BasinArgs a;
        a.p[0]  = st.dev_host_k_i8;
        a.p[1]  = st.dev_host_v_i8;
        a.p[2]  = st.dev_host_sk;
        a.p[3]  = st.dev_host_sv;
        a.p[4]  = is_q8_hot ? static_cast<const void*>(st.hot_k_q8) : static_cast<const void*>(st.hot_k);
        a.p[5]  = is_q8_hot ? static_cast<const void*>(st.hot_v_q8) : static_cast<const void*>(st.hot_v);
        a.p[6]  = st.src_cpu_blocks;
        a.p[7]  = st.dst_gpu_slots;
        a.p[8]  = st.admit_valid;
        a.p[9]  = d_wht_signs;
        a.p[10] = is_q8_hot ? st.hot_k_scale : nullptr;
        a.p[11] = is_q8_hot ? st.hot_v_scale : nullptr;
        a.n[0]  = cfg.n_head_kv;
        a.n[1]  = eff_cap;
        a.n[2]  = cfg.max_blocks();
        a.n[3]  = cfg.resident_blocks();
        a.n[4]  = cfg.block_size;
        a.n[5]  = cfg.head_dim;

        ResBuilder rb;
        rb.add(st.dev_host_k_i8, gpu::metal::Access::R);
        rb.add(st.dev_host_v_i8, gpu::metal::Access::R);
        rb.add(st.dev_host_sk, gpu::metal::Access::R);
        rb.add(st.dev_host_sv, gpu::metal::Access::R);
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

        std::vector<int8_t>  pk, pv;
        std::vector<float>   psk, psv;
        std::vector<int32_t> ph, ps;
        for (int32_t t = 0; t < total_tasks; ++t) {
            if (!h_val[static_cast<size_t>(t)]) continue;
            const int32_t h  = t / eff_cap;
            const int32_t sb = h_src[static_cast<size_t>(t)];
            const int32_t ds = h_dst[static_cast<size_t>(t)];
            if (h < 0 || h >= cfg.n_head_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) continue;
            const size_t idx = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(sb);
            const size_t cur = ph.size();
            pk.resize((cur + 1) * be);
            pv.resize((cur + 1) * be);
            psk.resize((cur + 1) * static_cast<size_t>(B));
            psv.resize((cur + 1) * static_cast<size_t>(B));
            std::memcpy(pk.data() + cur * be, st.host_k_i8 + idx * be, be);
            std::memcpy(pv.data() + cur * be, st.host_v_i8 + idx * be, be);
            std::memcpy(psk.data() + cur * static_cast<size_t>(B), st.host_k_scale + idx * static_cast<size_t>(B), static_cast<size_t>(B) * sizeof(float));
            std::memcpy(psv.data() + cur * static_cast<size_t>(B), st.host_v_scale + idx * static_cast<size_t>(B), static_cast<size_t>(B) * sizeof(float));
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
            dispatch_one(nullptr, nullptr, nullptr, nullptr,
                         cfg.max_blocks(), blk0, blk0, n_blks, in_tok_offset);
        } else if (use_uva) {
            dispatch_one(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                         cfg.max_blocks(), blk0, blk0, n_blks, in_tok_offset);
        } else {
            const int32_t M  = cfg.max_blocks();
            const int32_t B  = cfg.block_size;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, stage_cap_blks / cfg.n_head_kv);
            for (int32_t off = 0; off < n_blks; off += max_tile) {
                const int32_t nb = std::min(n_blks - off, max_tile);
                dispatch_one(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                             nb, blk0 + off, 0, nb, in_tok_offset + off * B);
                for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                    const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk0 + off);
                    const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(nb);
                    bck(gpu::memcpy_async(st.host_k_i8 + dst_off * be, stage_k_dev + src_off * be, static_cast<size_t>(nb) * be, gpu::kDeviceToHost, stream), "non-uva prefill d2h k");
                    bck(gpu::memcpy_async(st.host_v_i8 + dst_off * be, stage_v_dev + src_off * be, static_cast<size_t>(nb) * be, gpu::kDeviceToHost, stream), "non-uva prefill d2h v");
                    bck(gpu::memcpy_async(st.host_k_scale + dst_off * B, stage_sk_dev + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), gpu::kDeviceToHost, stream), "non-uva prefill d2h sk");
                    bck(gpu::memcpy_async(st.host_v_scale + dst_off * B, stage_sv_dev + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), gpu::kDeviceToHost, stream), "non-uva prefill d2h sv");
                }
                bck(gpu::stream_synchronize(stream), "non-uva prefill sync");
            }
        }
    }

    void launch_seal_hot_slot(LayerState& st, int32_t src_slot, int32_t blk, gpu::Stream stream) {
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const bool is_q8_hot = cfg.hot_is_q8();

        auto dispatch_one = [&](int8_t* ck, int8_t* cv, float* csk, float* csv, int32_t cpu_M, int32_t host_blk) {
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
            dispatch_one(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv, cfg.max_blocks(), blk);
        } else {
            dispatch_one(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, 1, 0);
            const int32_t M  = cfg.max_blocks();
            const int32_t B  = cfg.block_size;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk);
                bck(gpu::memcpy_async(st.host_k_i8 + dst_off * be, stage_k_dev + static_cast<size_t>(h) * be, be, gpu::kDeviceToHost, stream), "non-uva slot d2h k");
                bck(gpu::memcpy_async(st.host_v_i8 + dst_off * be, stage_v_dev + static_cast<size_t>(h) * be, be, gpu::kDeviceToHost, stream), "non-uva slot d2h v");
                bck(gpu::memcpy_async(st.host_k_scale + dst_off * B, stage_sk_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), gpu::kDeviceToHost, stream), "non-uva slot d2h sk");
                bck(gpu::memcpy_async(st.host_v_scale + dst_off * B, stage_sv_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), gpu::kDeviceToHost, stream), "non-uva slot d2h sv");
            }
            bck(gpu::stream_synchronize(stream), "non-uva slot sync");
        }
    }

    void rebuild_hot_slab_for_len(int32_t l, int32_t new_seq_len, bool preserve_sparse,
                                  int32_t preserve_open_tail_from_slot, gpu::Stream stream) {
        LayerState& st = layers[static_cast<size_t>(l)];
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
                BasinArgs a;
                a.p[0] = st.dev_host_k_i8;
                a.p[1] = st.dev_host_v_i8;
                a.p[2] = st.dev_host_sk;
                a.p[3] = st.dev_host_sv;
                a.p[4] = st.gpu_to_cpu;
                a.p[5] = is_q8_hot ? static_cast<const void*>(st.hot_k_q8) : static_cast<const void*>(st.hot_k);
                a.p[6] = is_q8_hot ? static_cast<const void*>(st.hot_v_q8) : static_cast<const void*>(st.hot_v);
                a.p[7] = d_wht_signs;
                a.p[8] = is_q8_hot ? st.hot_k_scale : nullptr;
                a.p[9] = is_q8_hot ? st.hot_v_scale : nullptr;
                a.n[0] = H;
                a.n[1] = M;
                a.n[2] = W;
                a.n[3] = B;
                a.n[4] = D;
                a.n[5] = full_blks;

                ResBuilder rb;
                rb.add(st.dev_host_k_i8, gpu::metal::Access::R);
                rb.add(st.dev_host_v_i8, gpu::metal::Access::R);
                rb.add(st.dev_host_sk, gpu::metal::Access::R);
                rb.add(st.dev_host_sv, gpu::metal::Access::R);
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
                std::vector<int8_t> pk, pv;
                std::vector<float> psk, psv;
                std::vector<int32_t> ph, ps;
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t s = 0; s < W; ++s) {
                        int32_t blk = g2c[static_cast<size_t>(h) * W + s];
                        if (blk < 0 || blk >= full_blks) continue;
                        const size_t idx = static_cast<size_t>(h) * M + static_cast<size_t>(blk);
                        const size_t cur = ph.size();
                        pk.resize((cur + 1) * be); pv.resize((cur + 1) * be);
                        psk.resize((cur + 1) * B); psv.resize((cur + 1) * B);
                        std::memcpy(pk.data() + cur * be, st.host_k_i8 + idx * be, be);
                        std::memcpy(pv.data() + cur * be, st.host_v_i8 + idx * be, be);
                        std::memcpy(psk.data() + cur * B, st.host_k_scale + idx * B, static_cast<size_t>(B) * sizeof(float));
                        std::memcpy(psv.data() + cur * B, st.host_v_scale + idx * B, static_cast<size_t>(B) * sizeof(float));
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
                    bck(gpu::stream_synchronize(stream), "restore tail sync");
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
        dispatch_set_scalars(st.d_seq_len, st.seq_len, st.d_step, st.step, st.d_eff_pos, eff, stream);
    }

    void launch_materialize(const int8_t* ck, const int8_t* cv, const float* csk, const float* csv,
                            const uint16_t* hot_k, const uint16_t* hot_v,
                            uint16_t* dst_k, uint16_t* dst_v,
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
        a.n[0] = H;
        a.n[1] = M_stride;
        a.n[2] = B;
        a.n[3] = D;
        a.n[4] = row0;
        a.n[5] = count;
        a.n[6] = flushed_rows;
        a.n[7] = tail_slot;

        ResBuilder rb;
        rb.add(ck, gpu::metal::Access::R);
        rb.add(cv, gpu::metal::Access::R);
        rb.add(csk, gpu::metal::Access::R);
        rb.add(csv, gpu::metal::Access::R);
        rb.add(hot_k, gpu::metal::Access::R);
        rb.add(hot_v, gpu::metal::Access::R);
        rb.add(dst_k, gpu::metal::Access::W);
        rb.add(dst_v, gpu::metal::Access::W);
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
        a.p[9]  = hot_k_scale;
        a.p[10] = hot_v_scale;
        a.n[0]  = H;
        a.n[1]  = M_stride;
        a.n[2]  = B;
        a.n[3]  = D;
        a.n[4]  = row0;
        a.n[5]  = count;
        a.n[6]  = flushed_rows;
        a.n[7]  = tail_slot;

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

    // Dequantize [row0, row0 + count) unconditionally from st.host_* (never reads st.hot_*).
    void materialize_from_host_f16(const LayerState& st, int32_t row0, int32_t count,
                                   uint16_t* dst_k_f16, uint16_t* dst_v_f16, gpu::Stream ms) {
        if (count <= 0) return;
        const int32_t H = cfg.n_head_kv;
        const int32_t M = cfg.max_blocks();
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (use_uva) {
            launch_materialize(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                               nullptr, nullptr, dst_k_f16, dst_v_f16,
                               M, row0, count, row0 + count, 0, ms);
        } else {
            const int32_t row_end = row0 + count;
            const int32_t b0 = row0 / B;
            const int32_t b1 = (row_end + B - 1) / B;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, stage_cap_blks / H);
            for (int32_t blk = b0; blk < b1; blk += max_tile) {
                const int32_t nb = std::min(b1 - blk, max_tile);
                for (int32_t h = 0; h < H; ++h) {
                    const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk);
                    const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(nb);
                    bck(gpu::memcpy_async(stage_k_dev + dst_off * be, st.host_k_i8 + src_off * be,
                                          static_cast<size_t>(nb) * be, gpu::kHostToDevice, ms), "non-uva mat_host k");
                    bck(gpu::memcpy_async(stage_v_dev + dst_off * be, st.host_v_i8 + src_off * be,
                                          static_cast<size_t>(nb) * be, gpu::kHostToDevice, ms), "non-uva mat_host v");
                    bck(gpu::memcpy_async(stage_sk_dev + dst_off * B, st.host_k_scale + src_off * B,
                                          static_cast<size_t>(nb) * B * sizeof(float), gpu::kHostToDevice, ms), "non-uva mat_host sk");
                    bck(gpu::memcpy_async(stage_sv_dev + dst_off * B, st.host_v_scale + src_off * B,
                                          static_cast<size_t>(nb) * B * sizeof(float), gpu::kHostToDevice, ms), "non-uva mat_host sv");
                }
                const int32_t tr0 = std::max(row0, blk * B);
                const int32_t tr1 = std::min(row_end, (blk + nb) * B);
                const int32_t tc  = tr1 - tr0;
                const int32_t local_row0  = tr0 - blk * B;
                const int64_t dst_row_off = static_cast<int64_t>(tr0 - row0) * H * D;
                launch_materialize(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                                   nullptr, nullptr,
                                   dst_k_f16 + dst_row_off, dst_v_f16 + dst_row_off,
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
    const int32_t L  = cfg.n_layers;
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
    impl_->use_uva = !cfg.disable_uva;

    try {
        bck(gpu::malloc_device(&impl_->shared_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "shared_scores");

        if (cfg.index_mode == BasinIndexMode::kSphereInt4 || cfg.host_quant == BasinHostQuant::kWhtInt4) {
            basinkv_generate_wht_signs(D, cfg.wht_seed, impl_->h_wht_signs);
            bck(gpu::malloc_device(&impl_->d_wht_signs, static_cast<size_t>(D) * sizeof(float)), "d_wht_signs");
            bck(gpu::memcpy_sync(impl_->d_wht_signs, impl_->h_wht_signs.data(), static_cast<size_t>(D) * sizeof(float),
                                 gpu::kHostToDevice), "upload d_wht_signs");
        }

        impl_->layers.resize(static_cast<size_t>(L));
        const bool   is_q8_hot     = cfg.hot_is_q8();
        const size_t hot_bytes     = static_cast<size_t>(W) * B * Hk * D * sizeof(uint16_t);
        const size_t hot_q8_bytes  = static_cast<size_t>(W) * B * Hk * D * sizeof(int8_t);
        const size_t hot_sc_bytes  = static_cast<size_t>(W) * B * Hk * (D / 32) * sizeof(uint16_t);
        const size_t host_kv_bytes = static_cast<size_t>(Hk) * M * B * static_cast<size_t>(hd);
        const size_t host_sc_bytes = static_cast<size_t>(Hk) * M * B * sizeof(float);

        for (int32_t l = 0; l < L; ++l) {
            LayerState& st = impl_->layers[static_cast<size_t>(l)];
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

            // Block summary index: kept only for layers that seal and score with it. Layers below
            // `summary_first_layer` are scored externally (--basinkv-qsa trunk) and never read it, so
            // their seal kernels see null and skip the write.
            if (cfg.layer_has_summary(l)) {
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

            bck(gpu::malloc_device(&st.d_seq_len, sizeof(int32_t)), "d_seq_len");
            bck(gpu::malloc_device(&st.d_step,    sizeof(int64_t)), "d_step");
            bck(gpu::malloc_device(&st.d_eff_pos, sizeof(long long)), "d_eff_pos");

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
        if (st.d_seq_len) gpu::free_device(st.d_seq_len);
        if (st.d_step) gpu::free_device(st.d_step);
        if (st.d_eff_pos) gpu::free_device(st.d_eff_pos);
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
const BasinKvConfig& BasinKvPool::config() const noexcept { return impl_->cfg; }
BasinKvFootprint BasinKvPool::footprint() const noexcept { return basinkv_estimate_footprint(impl_->cfg); }

BasinHotQuant BasinKvPool::hot_quant() const noexcept {
    return impl_ ? impl_->cfg.hot_quant : BasinHotQuant::kF16;
}

uint16_t* BasinKvPool::hot_k(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].hot_k;
}
uint16_t* BasinKvPool::hot_v(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].hot_v;
}
int8_t* BasinKvPool::hot_k_q8(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].hot_k_q8;
}
int8_t* BasinKvPool::hot_v_q8(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].hot_v_q8;
}
uint16_t* BasinKvPool::hot_k_scale(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].hot_k_scale;
}
uint16_t* BasinKvPool::hot_v_scale(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].hot_v_scale;
}
const long long* BasinKvPool::d_eff_pos(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].d_eff_pos;
}
const int32_t* BasinKvPool::d_gpu_to_cpu(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].gpu_to_cpu;
}
float* BasinKvPool::external_scores_buffer(int32_t layer) const noexcept {
    if (!impl_ || !impl_->initialized || layer < 0 || layer >= impl_->cfg.n_layers) return nullptr;
    return impl_->layers[static_cast<size_t>(layer)].ext_scores;
}
int64_t BasinKvPool::effective_pos(int64_t pos) const noexcept {
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int64_t res = static_cast<int64_t>(W) * B;
    return (pos < res) ? pos : (static_cast<int64_t>(W - 1) * B + (pos % B));
}
int32_t BasinKvPool::seq_len(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].seq_len;
}
int32_t BasinKvPool::resident_tokens() const noexcept { return impl_->cfg.resident_tokens(); }

void BasinKvPool::wait_layer_ready(int32_t layer, void*) {
    impl_->validate_layer(layer);
    // Lookahead runs stream-ordered on main_stream on Metal UMA -> zero cross-stream wait needed.
}

void BasinKvPool::join_all_pending(void*) {
    // Stream-ordered on main_stream.
}

void BasinKvPool::join_bg_in_capture(void*) {
    // Stream-ordered on main_stream inside Metal graph capture.
}

void BasinKvPool::mark_device_state_dirty() noexcept {
    if (!impl_) return;
    for (auto& st : impl_->layers) st.device_state_dirty = true;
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

void BasinKvPool::reset_layer(int32_t layer, void* main_stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int32_t D = impl_->cfg.head_dim;

    const int64_t g2c_n = static_cast<int64_t>(H) * W;
    const int64_t c2g_n = static_cast<int64_t>(H) * M;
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
    dispatch_set_scalars(st.d_seq_len, 0, st.d_step, 0, st.d_eff_pos, 0, ms);

    st.seq_len = 0;
    st.flushed_blks = 0;
    st.host_valid_rows = 0;
    st.step = 0;
    st.device_state_dirty = false;
}

void BasinKvPool::reset_all(void* main_stream) {
    if (!impl_->initialized) return;
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) reset_layer(l, main_stream);
}

void BasinKvPool::truncate_layer(int32_t layer, int32_t new_seq_len, void* main_stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(layer, ms);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    impl_->ensure_completed_tail_flushed(st, ms);

    if (new_seq_len <= 0) {
        reset_layer(layer, main_stream);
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
        st.host_valid_rows = std::max(new_full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        dispatch_set_scalars(st.d_seq_len, st.seq_len, st.d_step, st.step,
                             st.d_eff_pos, static_cast<long long>(new_seq_len - 1), ms);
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
        st.host_valid_rows = std::max(new_full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        const long long eff = static_cast<long long>(W - 1) * B + (new_open - 1);
        dispatch_set_scalars(st.d_seq_len, st.seq_len, st.d_step, st.step, st.d_eff_pos, eff, ms);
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
                materialize_range_f16(layer, new_full_blks * B, new_open,
                                      st.hot_k + dst_off, st.hot_v + dst_off, main_stream);
            }
            tail_from_slot = dst_slot;
        }
    }
    impl_->rebuild_hot_slab_for_len(layer, new_seq_len, /*preserve_sparse=*/true, tail_from_slot, ms);
}

void BasinKvPool::truncate_all(int32_t new_seq_len, void* main_stream) {
    if (!impl_->initialized) return;
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) truncate_layer(l, new_seq_len, main_stream);
}

void BasinKvPool::append_prefill_chunk_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                           int32_t start_pos, int32_t n_tokens, void* main_stream) {
    impl_->validate_layer(layer);
    if (n_tokens <= 0) return;
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null prefill k/v pointer");
    if (start_pos < 0 || start_pos + n_tokens > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: prefill chunk exceeds max_seq_len");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    if (start_pos < st.seq_len) {
        truncate_layer(layer, start_pos, main_stream);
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

    const bool is_q8_hot = impl_->cfg.hot_is_q8();

    // 1) Mid-block open tail completion / extension
    if (cur_pos % B != 0) {
        const int32_t blk  = cur_pos / B;
        const int32_t off  = cur_pos - blk * B;
        const int32_t take = std::min(n_tokens, B - off);
        const int32_t slot = (blk < W) ? blk : impl_->cfg.tail_slot();
        if (is_q8_hot) {
            dispatch_copy_f32_to_q8_rows(k_f32, v_f32, st.hot_k_q8, st.hot_v_q8,
                                         st.hot_k_scale, st.hot_v_scale,
                                         in_off, static_cast<int64_t>(slot) * B + off, take, row_elems, ms);
        } else {
            dispatch_copy_f32_to_f16_rows(k_f32, v_f32, st.hot_k, st.hot_v,
                                          in_off, static_cast<int64_t>(slot) * B + off, take, row_elems, ms);
        }
        cur_pos += take;
        in_off  += take;
        if (cur_pos % B == 0) {
            impl_->launch_seal_hot_slot(st, slot, blk, ms);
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
        dispatch_set_scalars(st.d_seq_len, st.seq_len, st.d_step, st.step,
                             st.d_eff_pos, static_cast<long long>(end_pos - 1), ms);
    } else {
        impl_->rebuild_hot_slab_for_len(layer, end_pos, /*preserve_sparse=*/true,
                                        (tail_rem > 0) ? open_slot : -1, ms);
    }
}

void BasinKvPool::materialize_range_f16(int32_t layer, int32_t row0, int32_t count,
                                        uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream) {
    impl_->validate_layer(layer);
    if (count <= 0) return;
    if (!dst_k_f16 || !dst_v_f16) throw std::invalid_argument("BasinKV: null materialize destination");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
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
            impl_->launch_materialize_q8(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                         st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                         dst_k_f16, dst_v_f16,
                                         M, row0, count, flushed_rows, tail_slot, ms);
        } else {
            impl_->launch_materialize(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                      st.hot_k, st.hot_v, dst_k_f16, dst_v_f16,
                                      M, row0, count, flushed_rows, tail_slot, ms);
        }
    } else {
        const int32_t row_end  = row0 + count;
        const int32_t host_end = std::min(row_end, flushed_rows);
        if (row0 < host_end) {
            const int32_t b0 = row0 / B;
            const int32_t b1 = (host_end + B - 1) / B;
            const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, impl_->stage_cap_blks / H);
            for (int32_t blk = b0; blk < b1; blk += max_tile) {
                const int32_t nb = std::min(b1 - blk, max_tile);
                for (int32_t h = 0; h < H; ++h) {
                    const size_t src_off = static_cast<size_t>(h) * M + static_cast<size_t>(blk);
                    const size_t dst_off = static_cast<size_t>(h) * nb;
                    bck(gpu::memcpy_async(impl_->stage_k_dev + dst_off * be, st.host_k_i8 + src_off * be, static_cast<size_t>(nb) * be, gpu::kHostToDevice, ms), "non-uva mat k");
                    bck(gpu::memcpy_async(impl_->stage_v_dev + dst_off * be, st.host_v_i8 + src_off * be, static_cast<size_t>(nb) * be, gpu::kHostToDevice, ms), "non-uva mat v");
                    bck(gpu::memcpy_async(impl_->stage_sk_dev + dst_off * B, st.host_k_scale + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), gpu::kHostToDevice, ms), "non-uva mat sk");
                    bck(gpu::memcpy_async(impl_->stage_sv_dev + dst_off * B, st.host_v_scale + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), gpu::kHostToDevice, ms), "non-uva mat sv");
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

void BasinKvPool::append_decode_token_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                          int32_t pos, void* main_stream) {
    impl_->validate_layer(layer);
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null decode k/v pointer");
    if (pos < 0 || pos >= impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: decode pos out of bounds");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    if (pos < st.seq_len) {
        truncate_layer(layer, pos, main_stream);
    } else if (pos > st.seq_len) {
        throw std::invalid_argument("BasinKV: non-contiguous decode append (pos > seq_len)");
    }

    const int32_t B = impl_->cfg.block_size;
    if (pos > 0 && (pos % B) == 0) {
        const int32_t prev_blk = (pos / B) - 1;
        if (impl_->use_uva) {
            impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), prev_blk,
                                            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                            pos, st.step, nullptr, nullptr, nullptr, ms);
        } else {
            impl_->launch_flush_rotate_seal(st, 1, 0,
                                            impl_->stage_k_dev, impl_->stage_v_dev, impl_->stage_sk_dev, impl_->stage_sv_dev,
                                            pos, st.step, nullptr, nullptr, nullptr, ms);
            const int32_t M  = impl_->cfg.max_blocks();
            const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            for (int32_t h = 0; h < impl_->cfg.n_head_kv; ++h) {
                const size_t dst_off = static_cast<size_t>(h) * M + static_cast<size_t>(prev_blk);
                bck(gpu::memcpy_async(st.host_k_i8 + dst_off * be, impl_->stage_k_dev + static_cast<size_t>(h) * be, be, gpu::kDeviceToHost, ms), "non-uva flush k");
                bck(gpu::memcpy_async(st.host_v_i8 + dst_off * be, impl_->stage_v_dev + static_cast<size_t>(h) * be, be, gpu::kDeviceToHost, ms), "non-uva flush v");
                bck(gpu::memcpy_async(st.host_k_scale + dst_off * B, impl_->stage_sk_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), gpu::kDeviceToHost, ms), "non-uva flush sk");
                bck(gpu::memcpy_async(st.host_v_scale + dst_off * B, impl_->stage_sv_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), gpu::kDeviceToHost, ms), "non-uva flush sv");
            }
            bck(gpu::stream_synchronize(ms), "non-uva flush sync");
        }
        st.flushed_blks = prev_blk + 1;
        st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
    }

    impl_->launch_append_decode(st, k_f32, v_f32, nullptr, nullptr, pos, st.step, ms);
    st.seq_len = pos + 1;
}

void BasinKvPool::submit_lookahead_f32(int32_t layer, const float* q_f32, void* main_stream, int32_t cap_override) {
    impl_->validate_layer(layer);
    if (!q_f32) throw std::invalid_argument("BasinKV: null lookahead q pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    const int32_t q_elems = impl_->cfg.n_head_q * impl_->cfg.head_dim;
    dispatch_stage_q_inc_step(st.q_staging, q_f32, q_elems, st.d_step, ms);
    ++st.step;

    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    if (st.seq_len <= W * B || impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;
    // Externally scored layer (--basinkv-qsa trunk) has no Quest/Sphere lookahead to run; its blocks
    // are selected by submit_select_from_scores(). Degrade to "no lookahead" instead of scoring null.
    if (!st.idx_k_min && !st.sphere_packed) return;

    const int32_t nb = (st.seq_len + B - 1) / B;
    const int32_t elig_start = impl_->cfg.sink_blocks;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    if (elig_end <= elig_start) return;

    // Stream-ordered directly on main_stream (zero cross-stream race on Metal UMA)
    impl_->launch_score(layer, st.q_staging, impl_->shared_scores, elig_start, elig_end, nullptr, ms);
    impl_->launch_topk_evict_rebind(st, impl_->shared_scores, elig_start, elig_end,
                                    nullptr, nullptr, eff_cap, st.step, ms);
    if (impl_->use_uva) {
        impl_->launch_uva_gather(st, eff_cap, ms);
    } else {
        impl_->run_non_uva_gather(st, eff_cap, ms);
    }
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
    a.n[0] = n_out_blocks;
    a.n[1] = n_qsa_blocks;
    a.n[2] = out_stride;
    a.n[3] = ratio;
    a.n[4] = n_kv;
    ResBuilder rb;
    rb.add(qsa_scores, gpu::metal::Access::R);
    rb.add(out, gpu::metal::Access::W);
    run_kernel("bkv_qsa_to_basin_blocks", a, to_stream(stream),
               {grid_div(n_out_blocks, 256), 1, 1}, 256, rb);
}

void BasinKvPool::submit_select_from_scores(int32_t layer, const float* scores_dev,
                                            void* main_stream, int32_t cap_override) {
    impl_->validate_layer(layer);
    if (!scores_dev) throw std::invalid_argument("BasinKV: null score plane for select");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    ++st.step;
    if (st.d_step) {
        dispatch_set_scalars(nullptr, 0, st.d_step, st.step, nullptr, 0, ms);
    }

    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    // Short context (<= W * B): every block is resident linearly, nothing to select or fetch.
    if (st.seq_len <= W * B || impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;

    const int32_t nb = (st.seq_len + B - 1) / B;
    const int32_t elig_start = impl_->cfg.sink_blocks;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    if (elig_end <= elig_start) return;

    const size_t score_bytes =
        static_cast<size_t>(impl_->cfg.n_head_kv) * static_cast<size_t>(impl_->cfg.max_blocks()) * sizeof(float);
    if (!st.ext_scores) {
        bck(gpu::malloc_device(&st.ext_scores, score_bytes), "ext_scores");
    }
    if (scores_dev != st.ext_scores) {
        bck(gpu::memcpy_async(st.ext_scores, scores_dev, score_bytes, gpu::kDeviceToDevice, ms), "copy ext_scores");
    }

    impl_->launch_topk_evict_rebind(st, st.ext_scores, elig_start, elig_end,
                                    nullptr, nullptr, eff_cap, st.step, ms);
    if (impl_->use_uva) {
        impl_->launch_uva_gather(st, eff_cap, ms);
    } else {
        impl_->run_non_uva_gather(st, eff_cap, ms);
    }
}

void BasinKvPool::append_decode_token_graph_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                                const long long* d_pos_ptr, void* main_stream) {
    impl_->validate_layer(layer);
    if (!impl_->use_uva) throw std::logic_error("BasinKV: graph decode requires UVA");
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null graph decode k/v pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];

    impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), -1,
                                    st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                    -1, 0, d_pos_ptr, st.d_seq_len, st.d_step, ms);
    impl_->launch_append_decode(st, k_f32, v_f32, d_pos_ptr, st.d_step, -1, 0, ms);
    st.device_state_dirty = true;
}

void BasinKvPool::submit_lookahead_graph_f32(int32_t layer, const float* q_f32, void* main_stream, int32_t cap_override) {
    impl_->validate_layer(layer);
    if (!impl_->use_uva) throw std::logic_error("BasinKV: graph lookahead requires UVA");
    if (!q_f32) throw std::invalid_argument("BasinKV: null graph lookahead q pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];

    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    const int32_t q_elems = impl_->cfg.n_head_q * impl_->cfg.head_dim;
    dispatch_stage_q_inc_step(st.q_staging, q_f32, q_elems, st.d_step, ms);
    st.device_state_dirty = true;

    if (impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;
    // Externally scored layer (--basinkv-qsa trunk): nothing to score here (see submit_lookahead_f32).
    if (!st.idx_k_min && !st.sphere_packed) return;

    // 100% stream-ordered on main_stream inside Metal graph capture (ICB-compatible)
    impl_->launch_score(layer, st.q_staging, impl_->shared_scores,
                        impl_->cfg.sink_blocks, 0, st.d_seq_len, ms);
    impl_->launch_topk_evict_rebind(st, impl_->shared_scores, impl_->cfg.sink_blocks, 0,
                                    st.d_seq_len, st.d_step, eff_cap, 0, ms);
    impl_->launch_uva_gather(st, eff_cap, ms);
}

void BasinKvPool::export_rows_f16(int32_t layer, int32_t first, int32_t count,
                                  uint16_t* dst_k_host, uint16_t* dst_v_host, void* main_stream) {
    impl_->validate_layer(layer);
    if (count <= 0) return;
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t  row_bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
    const int32_t chunk_cap = std::min<int32_t>(count, 2048);

    uint16_t *tmp_k = nullptr, *tmp_v = nullptr;
    bck(gpu::malloc_device(&tmp_k, static_cast<size_t>(chunk_cap) * row_bytes), "export tmp_k");
    try {
        bck(gpu::malloc_device(&tmp_v, static_cast<size_t>(chunk_cap) * row_bytes), "export tmp_v");
        for (int32_t off = 0; off < count; off += chunk_cap) {
            const int32_t m = std::min(count - off, chunk_cap);
            materialize_range_f16(layer, first + off, m, tmp_k, tmp_v, main_stream);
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

void BasinKvPool::import_rows_f16(int32_t layer, const uint16_t* src_k_host, const uint16_t* src_v_host,
                                  int32_t first, int32_t count, void* main_stream) {
    impl_->validate_layer(layer);
    if (count <= 0) return;
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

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
            append_prefill_chunk_f32(layer, fk, fv, first + off, m, main_stream);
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

void BasinKvPool::pad_zeros_to(int32_t layer, int32_t target_seq_len, void* main_stream) {
    impl_->validate_layer(layer);
    if (target_seq_len < 0 || target_seq_len > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: pad_zeros_to target_seq_len out of range");
    const LayerState& lst = impl_->layers[static_cast<size_t>(layer)];
    if (!lst.device_state_dirty && lst.seq_len >= target_seq_len) return;
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);
    const int32_t cur = impl_->layers[static_cast<size_t>(layer)].seq_len;
    if (cur >= target_seq_len) return;

    const int32_t need = target_seq_len - cur;
    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const int32_t chunk_cap = std::min<int32_t>(need, 2048);
    const size_t bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(row_elems) * sizeof(float);
    float* z = nullptr;
    bck(gpu::malloc_device(&z, bytes), "pad_zeros_to z");
    try {
        bck(gpu::memset_async(z, 0, bytes, ms), "pad_zeros_to memset");
        for (int32_t pos = cur; pos < target_seq_len;) {
            const int32_t m = std::min<int32_t>(target_seq_len - pos, chunk_cap);
            append_prefill_chunk_f32(layer, z, z, pos, m, main_stream);
            pos += m;
        }
        bck(gpu::stream_synchronize(ms), "pad_zeros_to sync");
    } catch (...) {
        gpu::free_device(z);
        throw;
    }
    gpu::free_device(z);
}

void BasinKvPool::copy_from(const BasinKvPool& src, void* main_stream) {
    if (&src == this) return;
    if (!impl_->initialized || !src.impl_->initialized)
        throw std::logic_error("BasinKV: copy_from called on uninitialized pool");
    const BasinKvConfig& c = impl_->cfg;
    const BasinKvConfig& sc = src.impl_->cfg;
    if (c.n_layers != sc.n_layers || c.n_head_q != sc.n_head_q || c.n_head_kv != sc.n_head_kv ||
        c.head_dim != sc.head_dim || c.block_size != sc.block_size ||
        c.resident_blocks() != sc.resident_blocks() || c.max_blocks() != sc.max_blocks() ||
        c.index_mode != sc.index_mode || c.host_quant != sc.host_quant || c.hot_quant != sc.hot_quant ||
        c.device_id != sc.device_id || c.summary_first_layer != sc.summary_first_layer) {
        throw std::invalid_argument("BasinKV: copy_from geometry/mode mismatch");
    }

    ScopedDevice dev(c.device_id);
    gpu::Stream ms = to_stream(main_stream);
    const_cast<BasinKvPool&>(src).join_all_pending(main_stream);
    join_all_pending(main_stream);
    if (ms) bck(gpu::stream_synchronize(ms), "copy_from pre-sync main");
    else    bck(gpu::device_synchronize(), "copy_from pre-sync device");
    src.impl_->read_dirty_scalars_after_sync(ms);

    const size_t Hq = static_cast<size_t>(c.n_head_q);
    const size_t Hk = static_cast<size_t>(c.n_head_kv);
    const size_t D  = static_cast<size_t>(c.head_dim);
    const size_t B  = static_cast<size_t>(c.block_size);
    const size_t W  = static_cast<size_t>(c.resident_blocks());
    const size_t M  = static_cast<size_t>(c.max_blocks());
    const size_t hd = static_cast<size_t>(c.host_kv_dim());
    const size_t hot_bytes    = W * B * Hk * D * sizeof(uint16_t);
    const size_t hot_q8_bytes = W * B * Hk * D * sizeof(int8_t);
    const size_t hot_sc_bytes = W * B * Hk * (D / 32) * sizeof(uint16_t);
    const size_t hm = Hk * M;
    const size_t be = B * hd;

    for (int32_t l = 0; l < c.n_layers; ++l) {
        const LayerState& s = src.impl_->layers[static_cast<size_t>(l)];
        LayerState& d = impl_->layers[static_cast<size_t>(l)];
        if (s.seq_len <= 0) {
            reset_layer(l, main_stream);
            continue;
        }
        if (c.hot_is_q8()) {
            bck(gpu::memcpy_async(d.hot_k_q8, s.hot_k_q8, hot_q8_bytes, gpu::kDeviceToDevice, ms), "copy_from hot_k_q8");
            bck(gpu::memcpy_async(d.hot_v_q8, s.hot_v_q8, hot_q8_bytes, gpu::kDeviceToDevice, ms), "copy_from hot_v_q8");
            bck(gpu::memcpy_async(d.hot_k_scale, s.hot_k_scale, hot_sc_bytes, gpu::kDeviceToDevice, ms), "copy_from hot_k_scale");
            bck(gpu::memcpy_async(d.hot_v_scale, s.hot_v_scale, hot_sc_bytes, gpu::kDeviceToDevice, ms), "copy_from hot_v_scale");
        } else {
            bck(gpu::memcpy_async(d.hot_k, s.hot_k, hot_bytes, gpu::kDeviceToDevice, ms), "copy_from hot_k");
            bck(gpu::memcpy_async(d.hot_v, s.hot_v, hot_bytes, gpu::kDeviceToDevice, ms), "copy_from hot_v");
        }
        if (c.layer_has_summary(l)) {
            if (c.index_mode == BasinIndexMode::kSphereInt4) {
                bck(gpu::memcpy_async(d.sphere_packed, s.sphere_packed, hm * (D / 2), gpu::kDeviceToDevice, ms),
                    "copy_from sphere_packed");
                bck(gpu::memcpy_async(d.sphere_scale, s.sphere_scale, hm * sizeof(float), gpu::kDeviceToDevice, ms),
                    "copy_from sphere_scale");
                bck(gpu::memcpy_async(d.sphere_radii, s.sphere_radii, hm * 2 * sizeof(uint16_t),
                                      gpu::kDeviceToDevice, ms), "copy_from sphere_radii");
            } else {
                bck(gpu::memcpy_async(d.idx_k_min, s.idx_k_min, hm * D, gpu::kDeviceToDevice, ms),
                    "copy_from idx_k_min");
                bck(gpu::memcpy_async(d.idx_k_max, s.idx_k_max, hm * D, gpu::kDeviceToDevice, ms),
                    "copy_from idx_k_max");
                bck(gpu::memcpy_async(d.idx_smin, s.idx_smin, hm * sizeof(float), gpu::kDeviceToDevice, ms),
                    "copy_from idx_smin");
                bck(gpu::memcpy_async(d.idx_smax, s.idx_smax, hm * sizeof(float), gpu::kDeviceToDevice, ms),
                    "copy_from idx_smax");
                bck(gpu::memcpy_async(d.tail_k_min, s.tail_k_min, Hk * D * sizeof(float), gpu::kDeviceToDevice, ms),
                    "copy_from tail_k_min");
                bck(gpu::memcpy_async(d.tail_k_max, s.tail_k_max, Hk * D * sizeof(float), gpu::kDeviceToDevice, ms),
                    "copy_from tail_k_max");
            }
        }
        bck(gpu::memcpy_async(d.d_seq_len, s.d_seq_len, sizeof(int32_t), gpu::kDeviceToDevice, ms),
            "copy_from d_seq_len");
        bck(gpu::memcpy_async(d.d_step, s.d_step, sizeof(int64_t), gpu::kDeviceToDevice, ms), "copy_from d_step");
        bck(gpu::memcpy_async(d.d_eff_pos, s.d_eff_pos, sizeof(long long), gpu::kDeviceToDevice, ms),
            "copy_from d_eff_pos");
        bck(gpu::memcpy_async(d.gpu_to_cpu, s.gpu_to_cpu, Hk * W * sizeof(int32_t), gpu::kDeviceToDevice, ms),
            "copy_from g2c");
        bck(gpu::memcpy_async(d.cpu_to_gpu, s.cpu_to_gpu, hm * sizeof(int32_t), gpu::kDeviceToDevice, ms),
            "copy_from c2g");
        bck(gpu::memcpy_async(d.last_selected_step, s.last_selected_step, Hk * W * sizeof(int64_t),
                              gpu::kDeviceToDevice, ms), "copy_from lrs");
        bck(gpu::memcpy_async(d.admitted_counter, s.admitted_counter, sizeof(uint64_t), gpu::kDeviceToDevice, ms),
            "copy_from admitted");
        bck(gpu::memcpy_async(d.q_staging, s.q_staging, Hq * D * sizeof(float), gpu::kDeviceToDevice, ms),
            "copy_from q_staging");
        if (s.ext_scores && d.ext_scores) {
            bck(gpu::memcpy_async(d.ext_scores, s.ext_scores, hm * sizeof(float), gpu::kDeviceToDevice, ms),
                "copy_from ext_scores");
        } else if (d.ext_scores) {
            bck(gpu::memset_async(d.ext_scores, 0, hm * sizeof(float), ms), "copy_from zero ext_scores");
        }

        const int32_t fb = std::clamp<int32_t>(s.flushed_blks, 0, c.max_blocks());
        const int32_t host_blks = std::clamp<int32_t>(
            std::max(fb, (s.host_valid_rows + c.block_size - 1) / c.block_size), 0, c.max_blocks());
        if (host_blks > 0) {
            const size_t kv_copy = static_cast<size_t>(host_blks) * be;
            const size_t sc_copy = static_cast<size_t>(host_blks) * B * sizeof(float);
            for (size_t h = 0; h < Hk; ++h) {
                const size_t blk_base = h * M;
                std::memcpy(d.host_k_i8 + blk_base * be, s.host_k_i8 + blk_base * be, kv_copy);
                std::memcpy(d.host_v_i8 + blk_base * be, s.host_v_i8 + blk_base * be, kv_copy);
                std::memcpy(d.host_k_scale + blk_base * B, s.host_k_scale + blk_base * B, sc_copy);
                std::memcpy(d.host_v_scale + blk_base * B, s.host_v_scale + blk_base * B, sc_copy);
            }
        }
        d.seq_len = s.seq_len;
        d.flushed_blks = fb;
        d.host_valid_rows = s.host_valid_rows;
        d.step = s.step;
        d.device_state_dirty = false;
    }
    bck(gpu::stream_synchronize(ms), "copy_from post-sync");
}

size_t BasinKvPool::packed_row_bytes() const noexcept {
    if (!impl_ || !impl_->initialized) return 0u;
    return basinkv_packed_row_bytes(impl_->cfg.n_head_kv, impl_->cfg.head_dim, impl_->cfg.host_quant);
}

void BasinKvPool::export_rows_packed(int32_t layer, int32_t first, int32_t count,
                                     uint8_t* dst_host, void* main_stream) {
    impl_->validate_layer(layer);
    if (count < 0) throw std::out_of_range("BasinKV: export_rows_packed negative count");
    if (count == 0) return;
    if (!dst_host) throw std::invalid_argument("BasinKV: null export_rows_packed destination");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    impl_->ensure_completed_tail_flushed(st, ms);
    if (first < 0 || first > st.seq_len || count > st.seq_len - first)
        throw std::out_of_range("BasinKV: export_rows_packed out of seq_len bounds");

    bck(gpu::stream_synchronize(ms), "export_rows_packed pre-sync");

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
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

    for (int32_t log_row = first; log_row < host_end; ++log_row) {
        const int32_t r   = log_row - first;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        uint8_t* rp = dst_host + static_cast<size_t>(r) * row_b;
        for (int32_t h = 0; h < H; ++h) {
            const size_t bidx = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk);
            const size_t ti   = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
            std::memcpy(rp + k_q_off  + static_cast<size_t>(h) * hd, st.host_k_i8 + ti * hd, hd);
            std::memcpy(rp + v_q_off  + static_cast<size_t>(h) * hd, st.host_v_i8 + ti * hd, hd);
            std::memcpy(rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), st.host_k_scale + ti, sizeof(float));
            std::memcpy(rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), st.host_v_scale + ti, sizeof(float));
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

void BasinKvPool::import_rows_packed(int32_t layer, const uint8_t* src_host,
                                     int32_t first, int32_t count, void* main_stream) {
    impl_->validate_layer(layer);
    if (count < 0) throw std::out_of_range("BasinKV: import_rows_packed negative count");
    if (count == 0) return;
    if (!src_host) throw std::invalid_argument("BasinKV: null import_rows_packed source");
    if (first < 0 || first > impl_->cfg.max_seq_len || count > impl_->cfg.max_seq_len - first)
        throw std::out_of_range("BasinKV: import_rows_packed exceeds max_seq_len");

    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    if (first > st.seq_len)
        throw std::invalid_argument("BasinKV: non-contiguous packed import (first > seq_len)");
    if (first < st.seq_len) {
        truncate_layer(layer, first, main_stream);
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

    const int32_t end_pos       = first + count;
    const int32_t start_blk     = first / B;
    const int32_t end_full_blks = end_pos / B;
    const int32_t open_rem      = end_pos % B;

    // Preserve any unsealed open-tail prefix [start_blk * B .. first) not yet in st.host_*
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
                    const size_t bidx = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(start_blk);
                    const size_t ti   = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
                    if (is_wht4) {
                        basinkv_quantize_vec_f16_wht4(k_src, impl_->h_wht_signs.data(), D,
                                                      reinterpret_cast<uint8_t*>(st.host_k_i8 + ti * hd),
                                                      st.host_k_scale + ti);
                        basinkv_quantize_vec_f16_wht4(v_src, impl_->h_wht_signs.data(), D,
                                                      reinterpret_cast<uint8_t*>(st.host_v_i8 + ti * hd),
                                                      st.host_v_scale + ti);
                    } else {
                        basinkv_quantize_vec_f16_int8(k_src, D, st.host_k_i8 + ti * hd, st.host_k_scale + ti);
                        basinkv_quantize_vec_f16_int8(v_src, D, st.host_v_i8 + ti * hd, st.host_v_scale + ti);
                    }
                }
            }
            st.host_valid_rows = first;
        }
    }

    // Scatter all `count` packed rows directly into st.host_* (zero double-quantization)
    for (int32_t r = 0; r < count; ++r) {
        const int32_t log_row = first + r;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const uint8_t* rp = src_host + static_cast<size_t>(r) * row_b;
        for (int32_t h = 0; h < H; ++h) {
            const size_t bidx = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk);
            const size_t ti   = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
            std::memcpy(st.host_k_i8 + ti * hd, rp + k_q_off + static_cast<size_t>(h) * hd, hd);
            std::memcpy(st.host_v_i8 + ti * hd, rp + v_q_off + static_cast<size_t>(h) * hd, hd);
            std::memcpy(st.host_k_scale + ti, rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
            std::memcpy(st.host_v_scale + ti, rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
        }
    }

    // Rebuild GPU block summary index (Quest or Sphere) for all newly completed blocks [start_blk .. end_full_blks)
    if (impl_->cfg.layer_has_summary(layer) && end_full_blks > start_blk) {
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
        dispatch_set_scalars(st.d_seq_len, end_pos, st.d_step, st.step,
                             st.d_eff_pos, static_cast<long long>(end_pos - 1), ms);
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
        dispatch_set_scalars(st.d_seq_len, end_pos, st.d_step, st.step, st.d_eff_pos, eff, ms);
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
        impl_->rebuild_hot_slab_for_len(layer, end_pos, /*preserve_sparse=*/true,
                                        (open_rem > 0) ? tslot : -1, ms);
        bck(gpu::stream_synchronize(ms), "import_packed sparse sync");
        st.host_valid_rows = end_pos;
    }
}

// ---- Test & diagnostic helpers ----

void BasinKvPool::score_layer_f32(int32_t layer, const float* q_f32, float* scores_out_dev, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    impl_->sync_layer_if_dirty(layer, s);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t nb = (st.seq_len + impl_->cfg.block_size - 1) / impl_->cfg.block_size;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    impl_->launch_score(layer, q_f32, scores_out_dev, impl_->cfg.sink_blocks, elig_end, nullptr, s);
}

void BasinKvPool::run_select_from_scores(int32_t layer, const float* scores_dev,
                                         int32_t elig_start, int32_t elig_end, int64_t step,
                                         int32_t cap_override, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    impl_->launch_topk_evict_rebind(st, scores_dev, elig_start, elig_end, nullptr, nullptr, eff_cap, step, s);
}

void BasinKvPool::read_page_tables(int32_t layer, std::vector<int32_t>& gpu_to_cpu,
                                   std::vector<int32_t>& cpu_to_gpu, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    gpu_to_cpu.resize(static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.resident_blocks());
    cpu_to_gpu.resize(static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks());
    bck(gpu::memcpy_async(gpu_to_cpu.data(), st.gpu_to_cpu, gpu_to_cpu.size() * sizeof(int32_t), gpu::kDeviceToHost, s), "read g2c");
    bck(gpu::memcpy_async(cpu_to_gpu.data(), st.cpu_to_gpu, cpu_to_gpu.size() * sizeof(int32_t), gpu::kDeviceToHost, s), "read c2g");
    bck(gpu::stream_synchronize(s), "read_page_tables sync");
}

void BasinKvPool::read_quest_index(int32_t layer, std::vector<int8_t>& k_min, std::vector<int8_t>& k_max,
                                   std::vector<float>& k_min_scale, std::vector<float>& k_max_scale, void* stream) {
    impl_->validate_layer(layer);
    if (impl_->cfg.index_mode != BasinIndexMode::kQuestInt8)
        throw std::logic_error("BasinKV: read_quest_index called in non-Quest mode");
    if (!impl_->layers[static_cast<size_t>(layer)].idx_k_min)
        throw std::logic_error("BasinKV: read_quest_index on a layer without a block summary index");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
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

void BasinKvPool::read_sphere_index(int32_t layer, std::vector<uint8_t>& packed, std::vector<float>& scale,
                                    std::vector<uint16_t>& radii_f16, void* stream) {
    impl_->validate_layer(layer);
    if (impl_->cfg.index_mode != BasinIndexMode::kSphereInt4)
        throw std::logic_error("BasinKV: read_sphere_index called in non-Sphere mode");
    if (!impl_->layers[static_cast<size_t>(layer)].sphere_packed)
        throw std::logic_error("BasinKV: read_sphere_index on a layer without a block summary index");
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const size_t hm = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks();
    packed.resize(hm * (impl_->cfg.head_dim / 2));
    scale.resize(hm);
    radii_f16.resize(hm * 2);
    bck(gpu::memcpy_async(packed.data(), st.sphere_packed, packed.size(), gpu::kDeviceToHost, s), "read sphere_packed");
    bck(gpu::memcpy_async(scale.data(), st.sphere_scale, hm * sizeof(float), gpu::kDeviceToHost, s), "read sphere_scale");
    bck(gpu::memcpy_async(radii_f16.data(), st.sphere_radii, hm * 2 * sizeof(uint16_t), gpu::kDeviceToHost, s), "read sphere_radii");
    bck(gpu::stream_synchronize(s), "read_sphere_index sync");
}

uint64_t BasinKvPool::read_admitted_count(int32_t layer, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    gpu::Stream s = to_stream(stream);
    uint64_t val = 0;
    bck(gpu::memcpy_async(&val, impl_->layers[static_cast<size_t>(layer)].admitted_counter,
                          sizeof(uint64_t), gpu::kDeviceToHost, s), "read admitted_counter");
    bck(gpu::stream_synchronize(s), "read_admitted_count sync");
    return val;
}

}  // namespace strata::poly
