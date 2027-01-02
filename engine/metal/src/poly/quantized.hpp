#pragma once
#include "hw_topo.hpp"
#include "strata/gpu/metal.hpp"
#include <cstdint>
#include <string>
namespace strata::kernels {
struct MmvqIds;
// Run all picks, but choose the K1 reduction width for one independent sequence.
bool native_mmvq_ids(int type, const MmvqIds& a, int count, int ni, int no, void* stream, int picks_per_seq);
}
namespace strata::poly {
/// Alias-safe epoch guard for reusing X_i8 + Xs inside dq_store across SameX dense INT8 prefill calls.
/// Epoch 0 disables caching / never reuses. Active epoch is thread_local so concurrent threads never clobber
/// each other and restoring epoch 0 never wipes a cached entry until invalidated or overwritten.
uint64_t dense_i8_x_epoch() noexcept;
void set_dense_i8_x_epoch(uint64_t epoch) noexcept;
void invalidate_dense_i8_x_cache() noexcept;
void invalidate_dense_i8_x_cache_if(uint64_t epoch) noexcept;
void clear_dense_i8_prequant() noexcept;
/// Runtime ablation toggle for STRATA_METAL_DENSE_I8_XCACHE (default on when STRATA_METAL_DENSE_I8 is active).
void set_dense_i8_x_cache_enabled(bool on) noexcept;
/// RAII guard that sets the calling thread's dense INT8 X_i8 cache epoch and restores the previous epoch on exit.
struct DenseI8EpochScope {
    uint64_t prev = 0;
    explicit DenseI8EpochScope(uint64_t ep) noexcept : prev(dense_i8_x_epoch()) {
        set_dense_i8_x_epoch(ep);
    }
    ~DenseI8EpochScope() {
        set_dense_i8_x_epoch(prev);
    }
    DenseI8EpochScope(const DenseI8EpochScope&) = delete;
    DenseI8EpochScope& operator=(const DenseI8EpochScope&) = delete;
};
}
namespace strata::poly::metal_detail {
struct QArgs {
    const void* p[24]{};
    uint64_t stride=0,xstride=0,ystride=0,offset=0;
    int ni=0,no=0,rows=0,count=0,every=1,kind=0;
};
static_assert(sizeof(QArgs)==248);

void qrun(const std::string&,const QArgs&,void*,gpu::metal::Grid,size_t=0);
const char* quant_name(int);
/// The GPU is Apple10 (M5 family), probed once (honors hw_topo test override).
bool is_apple10();
/// Active Apple10 16-row decode tile mode (0=off, 1=large-matrix auto/1, 2=all).
int metal_mulr16_mode();
/// GPU expert deduplication table size (256 on >=16 GPU cores on Apple9/Apple10 gen17 under autotune, 64 elsewhere).
int metal_dedup_max_count() noexcept;
/// Lossless pure Metal 3 MMA + constant-LUT kernels for IQ3_XXS / IQ3_S (STRATA_METAL_IQ3_MMA).
/// Default ON on Apple10 gen17 (>= 16 GPU cores) and verified apple9-m3-24g under autotune;
/// STRATA_METAL_IQ3_MMA=0/1 overrides on any Apple GPU.
bool metal_iq3_mma_enabled() noexcept;
/// Test override: -1 = env/tier default, 0 = off, 1 = on for STRATA_METAL_IQ3_MMA.
void set_iq3_mma_for_test(int mode) noexcept;
/// Apple10 4-warp K-split 256-K lossless MMA for Q8_0 (STRATA_METAL_Q8_KS4).
bool metal_q8_ks4_enabled() noexcept;
/// Metal k1/k1g/k1_gu_swiglu_q8 control for Q8_0, Q5_K, Q6_K MoE experts (STRATA_METAL_Q568_K1).
int metal_q568_k1_mode() noexcept;
/// Matrix-unit backend for Mmq::mul / mm_gemm_ex: Metal 4 MPP (mm.metal), pure Metal 3 simdgroup (mm_m3.metal),
/// or scalar Q8_1 fallback (None).
enum class MmBackend : int { None = 0, Metal3Simdgroup = 1, Metal4Mpp = 2 };
/// Active matrix-unit backend (honors STRATA_METAL_MM_BACKEND and set_mm_backend_for_test).
MmBackend mm_backend();
/// True iff STRATA_METAL_MM_BACKEND / test override permits Metal 4 MPP (auto or m4; false for m3/scalar).
/// Lock-free / compile-free policy query (never compiles pipelines).
bool mm_backend_is_m4() noexcept;
const char* mm_backend_name();
/// Test override: -1 = env/auto, 0 = None (scalar), 1 = Metal3Simdgroup, 2 = Metal4Mpp.
void set_mm_backend_for_test(int mode) noexcept;
/// Metal 3 simdgroup_half8x8 fast path for GemmPrec::F16_BF16 (STRATA_METAL_M3_BF16_F16;
/// explicit env > metal_tier_defaults_now().m3_bf16_f16, auto-ON on verified apple9-m4-16g and
/// apple10-64g+ strictly under Metal3Simdgroup, OFF on Metal 4 / scalar / unmeasured tiers unless
/// STRATA_METAL_M3_BROAD_OPT=1 or explicit =1; STRATA_METAL_AUTOTUNE=0 rolls back).
bool metal_m3_bf16_f16_enabled() noexcept;
/// Test override: -1 = env/tier default, 0 = off, 1 = on for STRATA_METAL_M3_BF16_F16.
void set_metal_m3_bf16_f16_for_test(int mode) noexcept;
/// Pure Metal 3 (MSL 3.1) cross-generation ops optimization switch (STRATA_METAL_M3_OPS_OPT;
/// default Direct on verified apple9-m3-24g under STRATA_METAL_AUTOTUNE, Off on all other tiers):
/// Off = 0 (byte-identical baseline), Direct = 1 (direct dispatch), Bandit = 2 (online two-way bandit on heavy ops).
/// Always returns Off when !gpu::metal::optimize(), !metal_autotune_enabled(), or hw_topo().is_apple11.
enum class MetalM3OpsMode : int { Off = 0, Direct = 1, Bandit = 2 };
MetalM3OpsMode parse_m3_ops_opt_str(const char* raw) noexcept;
MetalM3OpsMode metal_m3_ops_opt_policy(const char* raw_env, bool optimize, bool autotune,
                                       const MetalHwTopo& topo, bool m3_broad_opt = false) noexcept;
MetalM3OpsMode metal_m3_ops_opt_mode() noexcept;
bool metal_m3_ops_opt_enabled() noexcept;
/// Pure Metal 3 mma256[_32] enable gate for 8 low-bit formats (Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ1_S, IQ2_S, IQ1_M, Q2_0):
/// default ON strictly on verified apple9-m3-24g (MetalTierDefaults::lowbit_mma256); explicit STRATA_METAL_M3_OPS_OPT=1/2
/// enables opt-in testing on non-Apple11 Macs; STRATA_METAL_M3_OPS_OPT=0, STRATA_METAL_AUTOTUNE=0, or !optimize() rolls back.
bool metal_lowbit_mma256_enabled() noexcept;
/// Test override: -1 = env/tier default, 0 = Off, 1 = Direct, 2 = Bandit.
void set_metal_m3_ops_opt_for_test(int mode) noexcept;
/// Reset in-memory Metal 3 online bandit tables (for repeatable unit tests).
void reset_m3_ops_bandits_for_test() noexcept;
/// Focused test hooks for Metal 3 TK=64 fused quantized GEMM and Metal 3 Split-K dense GEMM:
/// -1 = follow STRATA_METAL_M3_OPS_OPT, 0 = force off (baseline), 1/2 = force on.
void set_m3_mm_tk64_for_test(int mode) noexcept;
/// mode: -1 = follow STRATA_METAL_M3_OPS_OPT, 0 = force baseline (ks=1), 1 = force Metal 3 Split-K (auto/forced).
/// Optional force_ks in {2,4,8} and force_tile in {1=64x32, 2=32x64, 3=64x64} allow exact test/sweep control.
void set_m3_gemm_sk_for_test(int mode, int force_ks = 0, int force_tile = 0) noexcept;
/// Choose Metal 3 Split-K factor in {0, 2, 4, 8} and tile (sk_tm, sk_tn) for poly_gemm_m3_*_sk_*.
int metal_m3_gemm_choose_sk(int m, int n, int k, int gpu_cores, int& sk_tm, int& sk_tn) noexcept;
/// Read-only diagnostic for SplitKStore device allocation capacity.
size_t splitk_store_cap_bytes() noexcept;
/// Self-test verifying SplitKStore OOM/null-lease accounting and cross-stream contention/sync invariants.
bool splitk_store_lease_safety_selftest(void* s1, void* s2) noexcept;
/// Pure policy inspection hooks for synthetic-topology & bandit unit tests (mirror live dispatch predicates).
int metal_mma256_nt_for_test(int type, int rows, uint32_t total_no, int ni);
const char* metal_mulr_q8_kernel_for_test(int rows, uint32_t no, int ni);
std::string metal_gu_swiglu_q8_kernel_for_test(int type, bool grouped, int ni, uint32_t* threads_out = nullptr);
bool metal_m3_q8_k4_fast1_allowed_for_test() noexcept;
uint64_t m3_mm_bandit_key_u64_for_test(int type, int64_t rows, int64_t nr, int64_t nc,
                                       bool has_bounds, bool has_from, int n) noexcept;
size_t m3_mm_bandit_slot_count_for_test() noexcept;
/// Concatenated MSL 3.1 source for poly_mm_m3 (block_source() + mm_m3.metal), for runtime dispatch and compile gates.
const std::string& mm_m3_source();
/// Mmq::quantize() keeps rows of `cols` values in fp16 and Mmq::mul() multiplies them on the matrix units (mm.metal
/// on Metal 4, mm_m3.metal on Metal 3): with --metal-optimize, where the active matrix backend compiles and cols
/// divides the backend's K step (mm_tile.tk on Metal 4, 32 on Metal 3). Else q8_1 rows and poly_mul, as before.
bool mm_rows(int64_t cols);
bool mm_gemm_ready();
/// Active Metal FlashAttention backend ("metal4", "metal3-mma", or "scalar").
const char* metal_flash_backend_name();
enum class GemmPrec : int { F32 = 0, F16 = 1, F16_BF16 = 2, BF16 = 3 };
/// y (m rows of n floats) = a (m rows of k values) times b (n rows of k values) by matmul2d, fp32/fp16/bf16 rows where
/// they lie (mm.metal's poly_gemm).  False when the matrix units are not there (as mm_rows()): nothing is queued.
bool mm_gemm(const void* a,const void* b,float* y,int m,int n,int k,bool f32,void* stream);
bool mm_gemm_ex(const void* a,const void* b,float* y,int m,int n,int k,GemmPrec prec,void* stream);
void to_half(const float* x,void* out_h,int64_t cols,int64_t ld,int64_t rows,void* stream);
/// Off: q8_1 rows and poly_mul even where mm_rows() could hold (STRATA_METAL_MM=0 sets it at start), for tests and
/// comparisons.
void allow_mm_rows(bool on);
/// mm.metal's tile as "rows,outputs,values,simdgroups" (an instance mm.metal has); null: the default.  For benchmarks.
void set_mm_tile(const char* tile);
/// Test hook: mode -1 = env default, 0 = off, 1 = k256, 2 = row; force_non_a10 bypasses is_apple10() guard;
/// min_n / min_k / max_k >= 0 override the shape gates (-1 keeps env default; max_k = 0 means unlimited).
void set_dense_i8_mode(int mode, bool force_non_a10 = false, int min_n = -1, int min_k = -1, int max_k = -1);
/// Test hook: mode -1 = env default, 0 = off, 1 = on; force_non_a10 bypasses is_apple10() guard.
void set_gemm_auto_tile_mode(int mode, bool force_non_a10 = false);
/// Active state of STRATA_METAL_GEMM_AUTO_TILE (Apple10 gen17 under prefill_fuse by default; Apple11 stays off).
bool metal_gemm_auto_tile_active() noexcept;
/// Test hook: mode -1 = env default, 0 = off, 1 = on for STRATA_METAL_GEMM_SPLITK.
void set_gemm_splitk_mode(int mode);
/// Active state of STRATA_METAL_GEMM_SPLITK (default autotune on Apple9/Apple10 gen17; Apple11 stays off).
bool metal_gemm_splitk_active() noexcept;
/// Opt-in Apple10 small-N Split-K dense GEMM occupancy path (STRATA_METAL_GEMM_SMALL_N_SK, default 0).
/// Active only when gpu::metal::optimize(), hw_topo().is_apple10, and mm_backend() == MmBackend::Metal4Mpp.
bool metal_gemm_small_n_sk_enabled() noexcept;
/// Test hook: v = -1 (env default), 0 (off), 1 (on; still subject to optimize/Apple10/Metal4Mpp gates).
void metal_gemm_small_n_sk_set_override(int v) noexcept;
/// Choose small-N Split-K factor in {0, 2, 4, 8} for poly_gemm_*_sk_64_32_4 (K-split aligned to 256).
int metal_gemm_small_n_sk_choose_ks(int m, int n, int k, int gpu_cores) noexcept;
/// Test hook: mode -1 = env default, 0 = off, 1 = on.
void set_mm_16x32_mode(int mode);
/// Test hook: mode -1 = env default, 0 = off, 1 = on for STRATA_METAL_DQ_CACHE_I8.
void set_dq_cache_i8_enabled_for_test(int mode);
/// Test hook: mode -1 = env default, 0 = off, 1 = on for STRATA_METAL_Q8_DECODE_V2;
/// fast_mode -1 = default, 0 = fast2, 1 = fast4_2, 2 = fast4.
void set_q8_decode_v2_for_test(int mode, int fast_mode = -1) noexcept;
bool metal_q8_decode_v2_enabled() noexcept;
int metal_q8_fast_mode() noexcept;
/// Specialized multi-row IQ4_XS decode kernels (STRATA_METAL_IQ4XS_FAST, unset = Apple10 gen17 && > 24 GiB,
/// or Apple9 base tier with autotune ON) and test override (-1 = env/auto, 0 = off, 1 = on).
bool metal_iq4xs_fast_enabled();
void set_iq4xs_fast_for_test(int mode) noexcept;
/// Opt-in Apple10 Metal 4 prefill acceleration (STRATA_METAL_PREFILL_A10, default 0).
/// Gated on hw_topo().is_apple10 && gpu::metal::optimize() (unless test force_non_a10 is set).
bool metal_prefill_a10_enabled() noexcept;
/// Sub-toggle for Apple10 dense INT8 & narrow-N prefill promotion (STRATA_METAL_PREFILL_A10_DENSE, default ON when master is ON).
bool metal_prefill_a10_dense_enabled() noexcept;
/// Test hook: master/dense in {-1 = env default, 0 = off, 1 = on}; force_non_a10 bypasses is_apple10() guard.
void set_prefill_a10_for_test(int master, int dense = -1, bool force_non_a10 = false) noexcept;
/// Test hook to force a specific poly_gemm_i8_row tile or Split-K variant (Auto = production selector).
enum class DenseI8RowTile : int {
    Auto = 0,
    T64x32 = 1,
    T64x64 = 2,
    T128x64 = 3,
    SplitK2_64x64 = 4,
    SplitK2_128x64 = 5,
    SplitKDyn2_64x64 = 6,
    SplitKDyn4_64x64 = 7,
    SplitKDyn8_64x64 = 8,
    SplitKDyn16_64x64 = 9,
};
void set_dense_i8_row_tile_for_test(DenseI8RowTile tile) noexcept;
/// Opt-in Apple10 dense INT8 small-N SplitK2_128x64 promotion and 128-thread quantizer trimming for K <= 2048
/// (STRATA_METAL_DENSE_I8_SPLITK_SMALL_N, default 0).
bool dense_i8_splitk_small_n_enabled() noexcept;
/// Test hook: mode -1 = env default, 0 = off, 1 = on for STRATA_METAL_DENSE_I8_SPLITK_SMALL_N.
void set_dense_i8_splitk_small_n_for_test(int mode) noexcept;
/// Opt-in row-chunked dense INT8 prefill fallback when X_i8 + W_i8 exceeds the 64 MiB dq_store cap
/// (STRATA_METAL_DENSE_I8_ROW_CHUNK, default OFF). Dequantizes W once and chunks FP16 X in 128-row aligned slices
/// (or >=1 row when <128 fit).
bool dense_i8_row_chunk_enabled() noexcept;
/// Test hook: mode -1 = env default, 0 = off, 1 = on for STRATA_METAL_DENSE_I8_ROW_CHUNK.
void set_dense_i8_row_chunk_for_test(int mode) noexcept;
/// Opt-in Apple10 R=128..256 dense INT8 tile/split-K dispatch + GR w_up PersistentWCache
/// (STRATA_METAL_DENSE_I8_R256_OPT=1, default OFF).
bool metal_dense_i8_r256_opt_enabled() noexcept;
/// Test hook: mode -1 = env default, 0 = off, 1 = on for STRATA_METAL_DENSE_I8_R256_OPT.
void set_dense_i8_r256_opt_for_test(int mode) noexcept;
/// Opt-in direct FP32 -> row-INT8 dense GEMM (bypasses poly_tohalf + poly_half_to_i8_row for R >= 128).
/// Returns false when STRATA_METAL_DENSE_I8_R256_OPT is off or shape/type/alignment is ineligible.
bool metal_dense_i8_mul_f32(const void* w, int type, int64_t nr, int64_t nc,
                            const float* x, int64_t total, float* y, void* stream);
/// Callback that writes directly quantized per-row INT8 activations `(x_i8 [total, nc], xs [total])`
/// into caller-leased DqStore memory. Must return false without dispatching if ineligible.
using DirectI8XProducerFn = bool (*)(void* ctx, void* x_i8, void* xs,
                                     size_t x_i8_bytes, size_t xs_bytes, void* stream);
/// Fail-closed direct-INT8 dense GEMM: validates all DenseI8 Row preconditions, reserves weights
/// (PersistentWCache / LayerDqCache / DqStore) and leases DqStore up front, invokes `producer_fn`
/// to populate `(x_i8, xs)` directly with zero FP16/FP32 intermediate round-trip, and executes the
/// INT8 GEMM into `y`. Returns false BEFORE invoking `producer_fn` if ineligible or out of scratch.
/// When `preserve_f32_xcache` is true (ONLY for ShExp `sh_down` immediately preceding MoE), a live
/// FP32-source DenseI8XCache entry in DqStore is preserved at `[0..xc.x_part)` when space permits.
bool metal_dense_i8_mul_direct_x(const void* w, int type, int64_t nr, int64_t nc,
                                 int64_t total, float* y, void* stream,
                                 DirectI8XProducerFn producer_fn, void* producer_ctx,
                                 bool preserve_f32_xcache = false) noexcept;
/// Direct-FP32 DenseI8 Row GEMM gated by the caller's policy (does not require r256_opt).
/// When `tag_f32_borrow` is true (ONLY for ShExp `sh_gate`/`sh_up` inside Engine::moe_rows),
/// tags DenseI8XCache with `src_f32 = x` so downstream `moe_mpp_a10` can borrow `(x_i8, xs)`
/// with zero duplicate quantization.
bool metal_dense_i8_mul_f32_direct(const void* w, int type, int64_t nr, int64_t nc,
                                   const float* x, int64_t total, float* y, void* stream,
                                   bool tag_f32_borrow = false) noexcept;
/// Opt-in zero-copy 2-pointer horizontal pairing for R in [128, 512] (nr1 == nr2 <= 512, PersistentWCache backed).
/// Returns false when STRATA_METAL_DENSE_I8_R256_OPT or PersistentWCache is off/ineligible (0 B on < 96 GiB).
bool metal_dense_i8_mul_pair(const void* w1, const void* w2, int type, int64_t nr1, int64_t nr2, int64_t nc,
                             const void* x, bool x_is_f32, int64_t total, float* y1, float* y2, void* stream);
/// Read-only MSL block preamble (`metal_stdlib` + `strata-quant-common.h` + `dequant.metal`).
const std::string& quant_block_source();
/// Read-only MSL source for poly_mm (block_source() + mm.metal), for compile checks and parity tests.
const std::string& mm_source();
/// Release one active DqStore lease (paired with DqStoreLease / dense_i8_prepare_prequant_row_x).
void dq_store_end_lease() noexcept;
/// RAII lease on DqStore device scratch: keeps DqStore pinned against concurrent release_uncaptured()
/// until the caller finishes encoding GPU commands using `ptr`.
struct DqStoreLease {
    void* ptr = nullptr;
    bool leased = false;

    DqStoreLease() = default;
    DqStoreLease(void* p, bool is_leased) noexcept : ptr(p), leased(is_leased) {}
    DqStoreLease(const DqStoreLease&) = delete;
    DqStoreLease& operator=(const DqStoreLease&) = delete;
    DqStoreLease(DqStoreLease&& o) noexcept : ptr(o.ptr), leased(o.leased) {
        o.ptr = nullptr;
        o.leased = false;
    }
    DqStoreLease& operator=(DqStoreLease&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            leased = o.leased;
            o.ptr = nullptr;
            o.leased = false;
        }
        return *this;
    }
    void reset() noexcept {
        if (leased) {
            dq_store_end_lease();
            leased = false;
        }
        ptr = nullptr;
    }
    ~DqStoreLease() { reset(); }
    explicit operator bool() const noexcept { return ptr != nullptr; }
};
/// Pre-resolved device pointers for 1-dispatch paired INT8 GEMM inside a MetalParallelScope.
/// All weight dequants and X quantization complete before returning; callers hold `lease_out`
/// across the ParallelScope dispatch so DqStore cannot be released concurrently.
struct PreparedDenseI8Pair {
    const void* x_i8 = nullptr;
    const void* xs = nullptr;
    const void* w1_i8 = nullptr;
    const void* ws1 = nullptr;
    const void* w2_i8 = nullptr;
    const void* ws2 = nullptr;
    bool ok() const noexcept { return x_i8 && xs && w1_i8 && ws1 && w2_i8 && ws2; }
};
/// Pre-warms PersistentWCache for (w1, w2) and pre-quantizes `x` into DqStore strictly BEFORE a
/// MetalParallelScope, verifies `w1` remained resident after `w2` allocation and 16B alignment of
/// `ws1`/`ws2`, and populates `out` + `lease_out` so callers can issue a single barrier-free
/// `metal_a10_1pass_i8_mul_pair(...)` dispatch inside the scope. Fails closed (returns false).
bool metal_dense_i8_prepare_pair_for_parallel(const void* w1, const void* w2, int type,
                                              int64_t nr1, int64_t nr2, int64_t nc,
                                              const void* x, bool x_is_f32, int64_t total,
                                              void* stream, PreparedDenseI8Pair& out,
                                              DqStoreLease& lease_out) noexcept;
/// Borrow cached per-row INT8 `(x_i8, xs)` quantized directly from FP32 `src_f32` in DenseI8XCache,
/// holding an RAII DqStoreLease while the caller encodes reads (e.g. `moe_mpp_a10` copy gather).
/// One-shot consumes the `src_f32` tag so a later call with modified `*src_f32` cannot reuse stale data.
bool metal_dense_i8_borrow_cached_x_f32(const float* src_f32, int64_t m, int64_t k, void* stream,
                                        const void*& out_x_i8, const void*& out_xs,
                                        DqStoreLease& out_lease) noexcept;
/// Shared bounded scratch (<= 64 MiB) for Metal dequant / INT8 prefill paths.
/// Calls strata::poly::invalidate_dense_i8_x_cache() whenever non-null memory is returned.
/// The streamless overload conservatively pins DqStore against uncaptured release (unknown caller stream may be capturing).
void* dq_store_ensure(size_t bytes);
void* dq_store_ensure(size_t bytes, void* s);
/// Lease-protected DqStore acquisition (non-pinning on uncaptured streams, safe against concurrent release_uncaptured()).
DqStoreLease dq_store_ensure_leased(size_t bytes, void* s);
/// Returns device pointer to FP16 [nr, nc] weights (cached in layer_dq_cache when active, else dq_store),
/// passing F16 (type 1) weights through directly, or nullptr if unsupported / too large / alloc fails.
const void* dq_to_half_cached(const void* w, int type, int64_t nr, int64_t nc, void* s);
/// Same as dq_to_half_cached(), additionally populating `lease` when backed by DqStore so callers can hold
/// the RAII lease across dispatch encoding.
const void* dq_to_half_cached_leased(const void* w, int type, int64_t nr, int64_t nc, void* s, DqStoreLease& lease);
size_t dq_store_max_bytes() noexcept;
/// Read-only diagnostics for DqStore geometric power-of-2 capacity and retired-slab bytes.
size_t dq_store_cap_bytes() noexcept;
size_t dq_store_retired_bytes() noexcept;
/// Release DqStore device allocations (current + retired slabs) when not pinned by graph capture,
/// no active RAII lease is held, and the calling stream is not capturing. Synchronizes before freeing
/// and invalidates DenseI8XCache under the store lock.
void dq_store_release_uncaptured(void* s) noexcept;
/// Whether end_read() / dq_cache_free() should release uncaptured DqStore scratch
/// (STRATA_METAL_DQ_STORE_RELEASE: 0 disables, 1 enables, unset defaults ON on <= 18 GiB unified memory
/// and keeps the #955 Apple10/splitk/GR-i8 condition everywhere else).
bool dq_store_release_on_end_read_enabled() noexcept;
/// Test-only override for STRATA_METAL_DQ_STORE_RELEASE: -1 = read env, 0 = force off, 1 = force on.
void set_dq_store_release_for_test(int mode) noexcept;
/// Test-only hook to clear DqStore's sticky capture pin after isolated capture-pin unit tests.
void dq_store_reset_capture_pin_for_test() noexcept;
/// Thread-local RAII guard to keep Mmq::mul() on FP16 even when STRATA_METAL_DENSE_I8 is active
/// (e.g., STRATA_METAL_MOE_I8=gu down-projection fallback for non-by_at / cold experts).
struct ScopedSuppressDenseI8 {
    bool prev = false;
    explicit ScopedSuppressDenseI8(bool suppress = true) noexcept;
    ~ScopedSuppressDenseI8() noexcept;
    ScopedSuppressDenseI8(const ScopedSuppressDenseI8&) = delete;
    ScopedSuppressDenseI8& operator=(const ScopedSuppressDenseI8&) = delete;
};
/// Thread-local RAII guard to exclude mutable/reused expert slabs from PersistentWCache
/// (still allowing LayerDqCache / dq_store fallback).
struct ScopedSuppressPersistentWCache {
    bool prev = false;
    explicit ScopedSuppressPersistentWCache(bool suppress = true) noexcept;
    ~ScopedSuppressPersistentWCache() noexcept;
    ScopedSuppressPersistentWCache(const ScopedSuppressPersistentWCache&) = delete;
    ScopedSuppressPersistentWCache& operator=(const ScopedSuppressPersistentWCache&) = delete;
};
/// Whether SameX should assign epochs for INT8 reuse on this device.
bool dense_i8_x_cache_active() noexcept;
/// Test counters for dense INT8 X_i8 cache verification.
uint64_t dense_i8_x_cache_hits() noexcept;
uint64_t dense_i8_x_cache_misses() noexcept;
/// One-shot pre-quantized row-INT8 activation slot inside DqStore (used by GR dual-output
/// poly_a10_gr_{write_}norm_half_4s_i8 to skip poly_half_to_i8_row on the immediately following Mmq::mul).
/// Holds an RAII DqStore lease while `leased == true` so concurrent release_uncaptured cannot free DqStore
/// mid-dispatch, even if an exception unwinds before commit.
struct DenseI8PrequantSlot {
    void* base = nullptr;
    void* x_i8 = nullptr;
    void* xs = nullptr;
    size_t x_part = 0;
    uint64_t prep_gen = 0;
    bool leased = false;

    DenseI8PrequantSlot() = default;
    DenseI8PrequantSlot(const DenseI8PrequantSlot&) = delete;
    DenseI8PrequantSlot& operator=(const DenseI8PrequantSlot&) = delete;
    DenseI8PrequantSlot(DenseI8PrequantSlot&& o) noexcept
        : base(o.base), x_i8(o.x_i8), xs(o.xs), x_part(o.x_part), prep_gen(o.prep_gen), leased(o.leased) {
        o.leased = false;
    }
    DenseI8PrequantSlot& operator=(DenseI8PrequantSlot&& o) noexcept {
        if (this != &o) {
            release_lease();
            base = o.base;
            x_i8 = o.x_i8;
            xs = o.xs;
            x_part = o.x_part;
            prep_gen = o.prep_gen;
            leased = o.leased;
            o.leased = false;
        }
        return *this;
    }
    void release_lease() noexcept {
        if (leased) {
            dq_store_end_lease();
            leased = false;
        }
    }
    ~DenseI8PrequantSlot() { release_lease(); }
};
bool dense_i8_can_prequant_row_x(int64_t total, int64_t nc, void* stream) noexcept;
bool dense_i8_prepare_prequant_row_x(const void* x, int64_t total, int64_t nc, void* stream,
                                     DenseI8PrequantSlot& out) noexcept;
void dense_i8_commit_prequant_row_x(const void* x, int64_t total, int64_t nc, void* stream,
                                    const DenseI8PrequantSlot& slot) noexcept;
void dense_i8_clear_prequant_for_x(const void* x) noexcept;
/// Diagnostics for layer-local dense FP16 / INT8 dequant cache tests.
struct DqCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    size_t arena_bytes = 0;
    size_t used_bytes = 0;
    bool active = false;
    bool i8_enabled = true;
};
DqCacheStats dq_cache_stats();
void dq_cache_reset_stats();
/// Opt-in persistent cross-step dense INT8 W_i8 dequant cache (STRATA_METAL_DENSE_I8_WCACHE=1,
/// gated on Apple10 && host_ram_bytes >= 96 GiB; STRATA_METAL_DENSE_I8_WCACHE_MIB in [64, 8192], default 2048).
bool metal_dense_i8_wcache_enabled() noexcept;
/// Override for tests: -1 = env default, 0 = off, 1 = on (still subject to hardware gate).
void metal_dense_i8_wcache_set_override(int v) noexcept;
/// Invalidate any cached W_i8 entries whose source weight range overlaps [base, base + bytes).
/// O(1) atomic fast-path no-op when inactive/empty.
void metal_dense_i8_wcache_invalidate_range(const void* base, size_t bytes) noexcept;
/// Clear all cached W_i8 entries and reset arena cursor. O(1) atomic fast-path no-op when inactive/empty.
void metal_dense_i8_wcache_clear() noexcept;
/// Drop all cached W_i8 entries owned by `stream`; if cache becomes empty, free the arena and reset state.
/// O(1) atomic fast-path no-op when inactive and no arena is allocated.
void metal_dense_i8_wcache_release_stream(void* stream) noexcept;
/// Internal lookup/alloc/rollback helpers for sharing PersistentWCache across metal/src/poly callers
/// (e.g., gr_mpp_i8 static w_up K=256 INT8 cache with fmt_tag = 3).
/// Respects metal_dense_i8_wcache_enabled(), ScopedSuppressPersistentWCache, and stream graph capture.
void* metal_persistent_wcache_lookup_or_alloc(void* stream, const void* w, int type,
                                              int64_t nr, int64_t nc, int fmt_tag,
                                              size_t bytes, size_t w_src_bytes, bool& hit) noexcept;
void metal_persistent_wcache_rollback_alloc(void* stream, const void* w, int type,
                                            int64_t nr, int64_t nc, int fmt_tag, void* ptr) noexcept;
DqCacheStats metal_dense_i8_wcache_stats();
void metal_dense_i8_wcache_reset_stats() noexcept;
void prewarm_gdn_mpp();
void prewarm_gdn_wy_m3();
void prewarm_qsa_mpp();
void prewarm_gr_mpp();
/// Pure Metal 3 (MSL 3.1) chunkwise WY GDN prefill (STRATA_METAL_GDN_WY_M3; explicit env >
/// metal_tier_defaults_now().gdn_wy_m3, auto-ON on verified apple9-m4-16g under Metal3Simdgroup
/// and Metal4Mpp and on apple10-64g+ strictly under Metal3Simdgroup, OFF on Apple10 Metal 4 /
/// scalar / unmeasured tiers unless STRATA_METAL_M3_BROAD_OPT=1 or explicit =1; prioritized
/// below Metal 4 gdn_mpp, STRATA_METAL_AUTOTUNE=0 rolls back).
bool metal_gdn_wy_m3_enabled() noexcept;
/// Test hook: mode -1 = env/tier default, 0 = off, 1 = on for STRATA_METAL_GDN_WY_M3.
void set_metal_gdn_wy_m3_for_test(int mode) noexcept;
/// Selected chunkwise WY GDN prefill backend (Metal 4 matmul2d > pure Metal 3 simdgroup > legacy 4-kernel).
enum class GdnWyBackend : int { Legacy = 0, Metal4Mpp = 1, Metal3Wy = 2 };
/// Pure routing predicate for Metal 4 gdn_mpp enablement given architecture and STRATA_METAL_GDN_MPP env mode
/// (mpp_env_mode: -1 = unset/default -> is_apple10, 0 = explicit off, 1 = explicit on).
inline constexpr bool gdn_mpp_enabled_for(bool is_apple10, int mpp_env_mode) noexcept {
    return (mpp_env_mode < 0) ? is_apple10 : (mpp_env_mode != 0);
}
/// Pure routing predicate for opt-in Metal 3 gdn_wy_m3 fallback: only eligible when Metal 4 gdn_mpp
/// did not run (unavailable, disabled, or failed workspace init) and gdn_wy_m3 is both enabled and ready.
inline constexpr bool should_try_gdn_wy_m3(bool gdn_mpp_ran, bool wy_m3_enabled,
                                           bool wy_m3_ready) noexcept {
    return !gdn_mpp_ran && wy_m3_enabled && wy_m3_ready;
}
/// Pure routing priority selector for chunkwise WY GDN prefill:
/// Metal 4 matmul2d (gdn_mpp) first -> opt-in Metal 3 simdgroup (gdn_wy_m3) fallback -> legacy 4-kernel fallback.
inline constexpr GdnWyBackend select_gdn_wy_backend(bool is_apple10, int mpp_env_mode, bool mpp_ready,
                                                    bool wy_m3_enabled, bool wy_m3_ready) noexcept {
    const bool mpp_will_run = gdn_mpp_enabled_for(is_apple10, mpp_env_mode) && mpp_ready;
    if (mpp_will_run) return GdnWyBackend::Metal4Mpp;
    if (should_try_gdn_wy_m3(mpp_will_run, wy_m3_enabled, wy_m3_ready)) return GdnWyBackend::Metal3Wy;
    return GdnWyBackend::Legacy;
}
/// MSL 3.1 source for gdn_wy_m3.metal (FP32 state and BF16 state variants), for runtime dispatch and compile gates.
const std::string& gdn_wy_m3_source();
const std::string& gdn_wy_m3_bf16_source();
/// Fused residual add (optional) + RMS norm + FP16 output (for Metal prefill paths); falls back when unoptimized.
/// When y_half is non-null, requires y != nullptr and (n % 4) == 0 so fused and fallback paths share one contract.
void add_rms_norm_half(float* x, const float* add, const float* w, float* y, void* y_half,
                       int n, int rows, float eps, void* stream);
/// Single-launch fused post-sublayer RMSNorm + residual add (+ optional strided DFlash2 tap store)
/// + pre-sublayer RMSNorm -> FP32 xn + FP16 xh (requires n_embd <= 8192 && (n_embd % 32) == 0).
/// Eliminates cur_ HBM round-trip, second r[] load, and separate tap_copy_rows launch.
void muse_post_add_pre_rms_norm_half(const float* y_in, const float* w_post, float post_eps,
                                     float* r, const float* w_pre, float pre_eps,
                                     float* xn, void* xh, int n_embd, int rows, void* stream,
                                     float* tap_dst = nullptr, int64_t tap_stride = 0);
/// Direct 2-pointer fused Gate + Up + SwiGLU/GeGLU + Q8_1 for dense FFN decode (rows = 1..8; Q4_K, Q5_K, Q6_K, Q8_0).
bool dense_gu_swiglu_q8_supported(int ggml_type, int ni, int n_ff, int rows);
bool dense_gu_swiglu_q8(int ggml_type, const void* w_gate, const void* w_up,
                        const void* x_q8_1, void* q8_out,
                        int rows, int ni, int n_ff, void* stream);
bool dense_gu_geglu_q8(int ggml_type, const void* w_gate, const void* w_up,
                       const void* x_q8_1, void* q8_out,
                       int rows, int ni, int n_ff, void* stream);
/// Separate-pointer GeGLU directly into FP16 output (for Metal prefill without an FP32 h_ round-trip).
void geglu_half(const float* gate, const float* up, uint16_t* out_h, int64_t n, void* stream);
/// Test hooks: -1 = env/default, 0 = off, 1 = on.
void set_fused_norm_q8_for_test(int mode) noexcept;
void set_dense_gu_swiglu_for_test(int mode) noexcept;
/// Pure env/override flag check for STRATA_METAL_FP16_SLICE_GEMM (default OFF on non-Muse & Apple9/Metal3; never compiles pipelines).
bool metal_fp16_slice_gemm_flag_on() noexcept;
/// Lossless Metal 4 (Apple9/Apple10) & Metal 3 (opt-in) FP16 N-slice + M-chunk prefill GEMM
/// (STRATA_METAL_FP16_SLICE_GEMM). Reuses bounded dq_store (<= 64 MiB, 0 B extra persistent memory).
bool metal_fp16_slice_gemm_enabled() noexcept;
/// Test-only override for STRATA_METAL_FP16_SLICE_GEMM: -1 = env default (off), 0 = off, 1 = on.
void set_fp16_slice_gemm_for_test(int mode) noexcept;
/// Test-only direct entrypoint for FP16 N-slice + M-chunk GEMM (bypasses half_bytes > kDqMax size gate when
/// nr_slice_override > 0 or m_chunk_override > 0 so small/tail-N parity shapes exercise multi-slice paths).
bool metal_fp16_slice_mul_for_test(const void* w, int type, int64_t nr, int64_t nc,
                                   const void* x, int64_t total, float* y, void* stream,
                                   int64_t nr_slice_override = 0, int64_t m_chunk_override = 0);
}
