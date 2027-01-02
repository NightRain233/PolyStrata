// src/poly/dflash2_poly.hpp - standalone DFlash2 speculative drafter for strata-poly (CUDA & HIP; Metal stub).
//
// Loads directly from a HuggingFace / SpecForge DFlash2 directory (`config.json` + `model.safetensors`), such as
// RadixArk/Qwen4-35B-A3B-Dflash2, with native BF16, Q8_0, and Q4_0 matrix weight support (in-memory GPU quantization
// and tiling at load time — no external packing step required).
//
// Architecture (verified for RadixArk/Qwen4-35B-A3B-Dflash2):
//   context:  concat tapped target hidden states [n, n_taps * N] -> fc -> hidden_norm
//             -> per-layer k_proj (k_norm + NeoX RoPE) & v_proj -> KV ring slot (pos % kRing)
//   block:    B rows (anchor + (B - 1) mask tokens, B <= 8):
//             per layer: rms -> attention_conv.prepare -> q/k/v -> q/k norm + RoPE
//                        -> GQA attention over KV ring + block keys (sliding window, is_causal from config.json)
//                        -> o_proj -> attention_conv.finish + residual
//                        -> rms -> mlp_conv.prepare -> SwiGLU (gate, up, down) -> mlp_conv.finish + residual
//   selector: final rms -> target device LM head (rows 1..B-1) -> top-16 -> rank-256 bilinear path walk
//
// Reuses the target model's device-side `token_embd` (or host fallback with GPU-cached mask row) and `output.weight`
// without duplicating the LM head unless an explicit draft vocabulary shortlist is supplied.
#pragma once

#include "batch_df2_policy.hpp"
#include "poly_tree.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::poly {

struct Df2BatchSelectorView;

namespace muse_nvfp4_dense {
struct Nvfp4Matrix;
}  // namespace muse_nvfp4_dense

class DFlash2Drafter {
public:
    static constexpr int kMaxRows = 8;      ///< legacy Qwen4 max block size (anchor + up to 7 mask rows; DO NOT CHANGE)
#if !defined(STRATA_GPU_SYCL)
    static constexpr int kLandingRows = 16; ///< landing tap rows (covers M<=15 RO burst verify & block_size=16)
    static constexpr int kMaxBlockRows = 16;   ///< max supported block_size (e.g. Muse-Glimmer B=16)
    static constexpr int kMaxBlockDrafts = 15; ///< max supported drafted tokens per round (B - 1)
#else
    static constexpr int kLandingRows = kMaxRows;
    static constexpr int kMaxBlockRows = kMaxRows;
    static constexpr int kMaxBlockDrafts = 7;
#endif
    static constexpr int kMaxDrafts = 7;    ///< legacy Qwen4 max drafted tokens per round (DO NOT CHANGE)
#if defined(STRATA_GPU_METAL)
    static constexpr int kMaxBatchSlots = 65;    ///< max independent per-sequence KV ring slots (slot 0 + lazy 1..64)
    static constexpr int kMaxBatchReqs = 64;     ///< max simultaneous sequences per draft_batch() call (R256 opt-in; 16 for R64; 8 when off)
    static constexpr int kBatchLandingRows = 256; ///< device tap landing rows for batch verify (R256 opt-in; 64 for R64; 32 when off)
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    static constexpr int kMaxBatchSlots = 65;    ///< compile-time max slots on CUDA (runtime cap 8 when OFF, up to 64 when wide opt-in ON)
    static constexpr int kMaxBatchReqs = 64;     ///< max simultaneous sequences per draft_slots() call when wide opt-in ON
    static constexpr int kBatchLandingRows = 256; ///< max device landing/RO rows when wide opt-in ON (31 when OFF)
#else
    static constexpr int kMaxBatchSlots = 8;
    static constexpr int kMaxBatchReqs = 8;     ///< max simultaneous sequences per draft_batch() call
    static constexpr int kBatchLandingRows = 32; ///< device tap landing rows for batch verify (sum of seq windows)
#endif
    static constexpr int kMaxSlotRings = kMaxBatchReqs + 1;  ///< slot 0 + up to kMaxBatchReqs sequence rings (65 on CUDA/Metal, 9 on HIP/SYCL)
    static constexpr int kRing = 2064;      ///< KV ring slots per layer (2048 sliding window + 16 slack)
    static constexpr int kTopK = 16;        ///< candidate selector top-k

    /// Runtime limit on simultaneous active batch slots (8 on CUDA when STRATA_POLY_CUDA_BATCH_DF2_WIDE is OFF;
    /// 8..64 when ON; compile-time kMaxBatchSlots on Metal/HIP/SYCL).
    static int effective_max_batch_slots() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        const int wide = cuda_batch_df2_wide_slots();
        return wide > 0 ? std::min(kMaxBatchReqs, wide) : 8;
#else
        return kMaxBatchSlots;
#endif
    }
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    int max_batch_slots() const noexcept { return kMaxBatchSlots; }
    bool wide_batch_supported() const noexcept { return false; }
#else
    int max_batch_slots() const noexcept;
    bool wide_batch_supported() const noexcept;
#endif

    /// One sequence's request in a multi-sequence `draft_batch()` call.
    struct BatchSlotReq {
        int slot = 0;         ///< KV ring slot index in [0, kMaxBatchSlots)
        int row_off = 0;      ///< starting row offset in batch_taps_dev (used when n_new > 0)
        int n_new = 0;        ///< number of new accepted context rows to ingest [0..kMaxRows]
        int64_t pos0 = 0;     ///< starting sequence position of those n_new rows (anchor pos = pos0 + n_new)
        int32_t anchor = 0;   ///< anchor token ID for the new draft block
        uint8_t tree_early = 0;   ///< 1 when Step A1 was precomputed by commit_batch_tree_step_a1_after()
        int8_t tree_idx[16] = {}; ///< pre-compaction local row indices within [row_off, row_off + tree_n)
    };

    enum class WeightQuant {
        kAuto = 0,   ///< default: respects STRATA_POLY_DF2_QUANT (bf16/q8_0/q4_0/nvfp4), else backend/tier default
        kBF16 = 1,   ///< native BF16 weights (Tensor Core m16n8k16 on sm_80+, FP32 fallback on HIP/older)
        kQ8_0 = 2,   ///< GPU-quantized tiled Q8_0 weights (dp4a / INT8 TC m16n8k32)
        kQ4_0 = 3,   ///< GPU-quantized tiled Q4_0 weights (dp4a / INT8 TC m16n8k32)
        kNVFP4 = 4,  ///< native ModelOpt NVFP4 weights (cuBLASLt sm_120+ persistent arena, BF16 conv/selector)
    };

    struct LoadOptions {
        WeightQuant quant = WeightQuant::kAuto;
        bool codebook_q4 = false;     ///< quantize selector codebooks to Q4_0 rows (~183 MiB VRAM saved)
        bool head_q4 = false;         ///< opt-in 4-bit (Q4_0) draft LM head copy (CUDA & HIP; target head untouched)
        bool head_screen = false;     ///< opt-in universal 2-bit shortlist + exact rescoring head (STRATA_POLY_DRAFT_SCREEN=1)
        bool ring_window_fallback = false; ///< clamp use_sliding_window=false configs to bounded (kRing-16) drafter ring
        int default_is_causal = -1; ///< fallback when config.json omits "is_causal": -1=backend default (Metal=false, CUDA=true), 0=false, 1=true
        int target_n_layer = 0;       ///< if > 0, enforces 0 <= tap < target_n_layer for every tap layer
        int target_n_embd = 0;        ///< if > 0, enforces hidden_size == target_n_embd
        int target_n_vocab = 0;       ///< if > 0, enforces draft vocab <= target_n_vocab
    };

    struct Config {
        int hidden_size = 0;
        int num_layers = 0;
        int num_heads = 0;
        int num_kv_heads = 0;
        int head_dim = 128;
        int intermediate_size = 0;
        int64_t vocab_size = 0;
        int block_size = 8;
        int sliding_window = 2048;
        bool use_sliding_window = true;
        bool is_causal = true;
        bool use_gemma_norm = false;
        float rope_theta = 10000000.0f;
        float rms_norm_eps = 1e-6f;
        int conv_kernel_size = 2;
        int conv_group_size = 16;
        int selector_rank = 256;
        int selector_top_k = 16;
        int mask_token_id = 0;
        float output_multiplier = 1.0f;
        float logit_softcap = 0.0f;
        std::vector<int> tap_layers;
    };

    /// Device embedding gather callback: tok_dev[0..n-1] -> out_dev[n][hidden_size] fp32 on stream.
    using EmbedFn = std::function<void(const int32_t* tok_dev, int n, float* out_dev, void* stream)>;
    /// Host embedding fallback: token id -> out_host[hidden_size] fp32.
    using HostEmbedFn = std::function<void(int32_t token, float* out_host)>;
    /// Optional custom LM head GEMM callback: computes Y[M, N] = X[M, K] @ W[N, K]^T * head_scale using caller scratch
    /// (zero alloc, CUDA Graph capture safe). Returns true iff executed (with head_scale already applied).
    using HeadGemmFn = std::function<bool(const void* head_w, float head_scale, const float* x_f32, float* y_f32,
                                          int M, int N, int K, void* stream, void* scratch, size_t scratch_bytes)>;

    DFlash2Drafter();
    ~DFlash2Drafter();
    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    /// Load directly from a directory containing `config.json` + `model.safetensors`, or a `.safetensors` file path.
    bool load(const std::string& path, int device, std::string& err, const LoadOptions& opts);
    bool load(const std::string& path, int device, std::string& err) { return load(path, device, err, LoadOptions{}); }

    /// Strict bounds check: 0 <= tap < target_n_layer for every tap layer (and non-empty).
    bool validate_taps(int target_n_layer, std::string& err) const;

    /// Bind target model's device-side `token_embd` buffer (GGUF type: F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K,
    /// Q6_K, IQ4_NL, IQ4_XS). Zero copy; runs directly inside the captured CUDA/HIP graph.
    bool bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err);

    /// Bind a custom device embedding gather callback (runs inside the captured CUDA/HIP graph).
    bool bind_embed_fn(EmbedFn fn, std::string& err);

    /// Bind a host embedding lookup (when the target keeps `token_embd` host-mapped, as Engine::tok_embd_ does).
    /// Pre-caches the constant mask token row in VRAM once and stages the anchor row via mapped pinned memory.
    bool bind_host_embed(HostEmbedFn fn, std::string& err);

    /// Bind target model's device-side `output.weight` (GGUF type: F32, BF16, or any native_mmvq type such as Q6_K).
    /// When `draft_vocab` is empty, reuses `head_w_dev` in place with zero extra weight VRAM.
    /// When `draft_vocab` is non-empty, gathers those rows once on GPU and maps candidate indices back via `draft_vocab`.
    bool bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                   const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale = 1.0f);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    /// Bind target model's persistent cuBLASLt NVFP4 LM head (non-owning). Bypasses 2-bit DraftHeadScreen
    /// and executes 1-pass cuBLASLt NVFP4 + topk directly inside solo & batched CUDA Graphs.
    bool bind_nvfp4_head(const muse_nvfp4_dense::Nvfp4Matrix& head, std::string& err);
    /// Bind an optional custom LM head GEMM callback (runs inside captured solo & batched CUDA/HIP Graphs).
    /// Invoked only for quantized head types taking the non-F32/non-BF16/non-cuBLASLt-NVFP4/non-screen/non-Q4
    /// path (e.g. `kTypeNVFP4` type 40). Cleared on subsequent bind_head() / bind_nvfp4_head() calls.
    void bind_head_gemm_fn(HeadGemmFn fn);
#else
    bool bind_nvfp4_head(const muse_nvfp4_dense::Nvfp4Matrix&, std::string& err) {
        err = "dflash2_poly: bind_nvfp4_head not supported on this backend";
        return false;
    }
    void bind_head_gemm_fn(HeadGemmFn) {}
#endif

#if !defined(STRATA_GPU_METAL)
    /// Optional: supply an externally owned 2-bit DraftHeadScreen table before `bind_head()` so Qwen4 avoids
    /// allocating a duplicate 151.6 MiB table when shared across drafters.
    void set_shared_screen_table(const void* tbl);
#else
    void set_shared_screen_table(const void*) {}
#endif

    /// Reset KV ring (invalidates all prior context slots via epoch increment).
    void reset();

#if defined(STRATA_GPU_METAL) || (!defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__))
    /// Observe prompt tokens for dynamic 2-segment DFlash2 LM head slice tier selection.
    void observe_prompt_tokens(int slot, const int32_t* tokens, int64_t n);
    /// Observe a single generated/anchor token for dynamic 2-segment DFlash2 LM head slice tier escalation.
    void observe_anchor_token(int slot, int32_t anchor);
    /// Side-effect-free probe: returns true iff observing `anchor` would escalate `slot`'s raw slice tier.
    bool peek_anchor_escalates_slice_tier(int slot, int32_t anchor) const noexcept;
    /// Reset language-tier slice state for `slot` (or all slots when `slot < 0`) at true session boundaries.
    void reset_slice_tier(int slot);
    /// Transfer language-tier slice state from `from_slot` to `to_slot` (e.g., deferred co-read retargeting).
    void copy_slot_slice_tier(int from_slot, int to_slot);
    /// Diagnostics / unit tests: current raw language-tier state for `slot`.
    uint8_t slot_slice_tier_for_test(int slot) const noexcept;
#else
    void observe_prompt_tokens(int, const int32_t*, int64_t) {}
    void observe_anchor_token(int, int32_t) {}
    bool peek_anchor_escalates_slice_tier(int, int32_t) const noexcept { return false; }
    void reset_slice_tier(int) {}
    void copy_slot_slice_tier(int, int) {}
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    /// Monotonically raise the solo CUDA 2-bit screen slice tier (0 -> 1 -> 2; use reset_slice_tier(0) to reset).
    void set_head_slice_tier(int tier);
    /// True when CUDA solo dynamic 2-bit screen slicing is eligible for the bound head/config/tier.
    bool head_screen_slice() const noexcept;
    /// Enable or disable the 2-bit shortlist draft head before `bind_head()` (no-op when `head_q4` is active).
    void set_head_screen(bool on);
#else
    void set_head_slice_tier(int) {}
    bool head_screen_slice() const noexcept { return false; }
    void set_head_screen(bool) {}
#endif

    /// Ingest `n` context rows of concatenated tapped features (`taps_dev`: [n][n_taps * N] fp32 on device)
    /// for positions `[pos0, pos0 + n)`. Supports arbitrary `n` (batched in chunks of 64 during prefill).
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);

    /// Async context ingestion for `n <= kMaxRows` rows; follow with context_wait() (or next draft()/context()).
    bool context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    bool context_wait(std::string& err);

    /// Pre-warm early context commit kernels & graphs on an idle device (prevents CUDA_MODULE_LOADING=LAZY
    /// deadlocks when commit_after() launches beside a live doorbell window; Basalt #1734). Resets the ring after.
    bool warm_commit(std::string& err);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    /// Pre-warm cuBLAS handle, scratch, and BF16 TC kernels for large-context prefill (STRATA_POLY_DF2_CTX_CUBLAS=1).
    void warm_ctx_cublas() noexcept;
#else
    void warm_ctx_cublas() noexcept {}
#endif

    /// Launch async context commit for `n` rows (`1..kMaxRows`) at `[pos0, pos0 + n)` from `taps_dev` on the
    /// drafter's dedicated early-commit stream once `ev_after` (cudaEvent_t) fires, overlapping target LM head.
    bool commit_after(void* ev_after, const float* taps_dev, int n, int64_t pos0, std::string& err);

    /// Queue a stream-ordered wait on `stream` (cudaStream_t) for any in-flight commit_after() before writing taps.
    void wait_early_commit(void* stream);

    /// Host-synchronize any in-flight commit_after() (no-op if idle).
    bool early_commit_sync(std::string& err);

    /// Device metadata layout for GPU-staged solo Tree16 cross-queue pre-submit.
    struct SoloMetaLayout {
        int meta_half = 0;
        int blk_off = 0;
        int anc_off = 0;
        int tok_off = 0;
        int total_ints = 0;
        int32_t epoch = 0;
        int32_t mask_tok = 0;
    };

    /// Read-only device pointers exposed for Stage-2 (T2) GPU Stage Kernels running on `q_cs`.
    struct SoloPresubmitDeviceRefs {
        const void* d_tree16 = nullptr;
        const int32_t* out_tok = nullptr;
        const float* out_prob = nullptr;
        const float* hsel = nullptr;
        const float* topval = nullptr;
        const int32_t* toptok = nullptr;
        const void* pred_cb = nullptr;
        const void* succ_cb = nullptr;
        int64_t vocab_size = 0;
        int rank = 0;
        int ndraft = 0;
        float out_mult = 1.0f;
        float softcap = 0.0f;
        bool cb_q4 = false;
    };

#if defined(STRATA_GPU_METAL)
    /// True when device-side token embedding (kDeviceBuf or kCallback) is bound so anchor can be read on GPU.
    bool has_device_embed() const;

    /// Expose `d_meta` layout for GPU-staged solo Tree16 cross-queue pre-submit.
    bool solo_meta_layout(SoloMetaLayout& out) const noexcept;

    /// Expose read-only GPU selector & tree16 device pointers for Stage-2 (T2) GPU Stage Kernels on `q_cs`.
    bool solo_presubmit_device_refs(SoloPresubmitDeviceRefs& out) const noexcept;

    /// Side-effect-free readiness check for Stage-2 (T2) async handoff while Draft(k) is still in-flight on `cs`.
    bool solo_presubmit_t2_graph_ready(const float* taps_dev, int n_ctx, int32_t anchor_next) const noexcept;

    /// Complete in-flight Draft(k) metadata handoff on `cs` without host stream sync (Stage(k) + ev_dv already queued).
    bool complete_solo_presubmit_async_handoff(int64_t pos0, int kept_n) noexcept;

    /// Pre-capture `fused_exec[n_ctx]` on idle drafter stream `cs` before target Verify begins.
    bool prepare_solo_presubmit_graph(const float* taps_dev, int n_ctx, std::string& err);

    /// Pure public Metal 4 cross-queue handoff: wait `ev_after` on `cs`, launch `fused_exec[n_ctx]`, and submit `cs`.
    bool launch_solo_presubmit_after_event(void* ev_after, const float* taps_dev, int n_ctx, int64_t pos0,
                                           std::string& err);

    /// Synchronize the pre-submitted draft on `cs`, advance slot 0 metadata by `kept_n`, and read outputs.
    bool finish_solo_presubmit(int64_t pos0, int kept_n, int32_t* drafts, float* probs, std::string& err);

    /// Record that the in-flight pre-submitted draft wrote `kept_n` rows at `pos0` into slot 0 KV ring,
    /// so even a subsequent `discard_solo_presubmit()` updates slot 0 CoW `high_pos` via `on_slot_write`.
    void mark_solo_presubmit_committed(int64_t pos0, int kept_n) noexcept;

    /// Synchronize and discard any in-flight pre-submitted draft (safe no-op when idle).
    void discard_solo_presubmit() noexcept;

    /// Unit-test accessor for slot 0 CoW `high_pos`.
    int64_t solo_slot0_high_pos_for_test() const noexcept;

    /// Single-sync verify+draft on `target_stream` (STRATA_METAL_DF2_FUSE_NEXT=1): evaluates greedy accept
    /// from `d_picks` vs `d_win_tok` on GPU, commits accepted rows `[0..right]`, and drafts the next block.
    bool draft_fused_after_window(const float* taps_dev, int t, const void* d_picks, const int32_t* d_win_tok,
                                  int64_t pos0, void* target_stream, std::string& err);

    /// Read fused draft results and optional accept count after `target_stream` has synchronized.
    void read_fused_draft(int32_t* drafts, float* probs, int* right_out = nullptr,
                          int32_t* anchor_out = nullptr);
#else
    bool has_device_embed() const { return false; }
    bool solo_meta_layout(SoloMetaLayout&) const noexcept { return false; }
    bool solo_presubmit_device_refs(SoloPresubmitDeviceRefs&) const noexcept { return false; }
    bool solo_presubmit_t2_graph_ready(const float*, int, int32_t) const noexcept { return false; }
    bool complete_solo_presubmit_async_handoff(int64_t, int) noexcept { return false; }
    bool prepare_solo_presubmit_graph(const float*, int, std::string& err) {
        err = "dflash2_poly: solo presubmit not supported on this backend";
        return false;
    }
    bool launch_solo_presubmit_after_event(void*, const float*, int, int64_t, std::string& err) {
        err = "dflash2_poly: solo presubmit not supported on this backend";
        return false;
    }
    bool finish_solo_presubmit(int64_t, int, int32_t*, float*, std::string& err) {
        err = "dflash2_poly: solo presubmit not supported on this backend";
        return false;
    }
    void mark_solo_presubmit_committed(int64_t, int) noexcept {}
    void discard_solo_presubmit() noexcept {}
    int64_t solo_slot0_high_pos_for_test() const noexcept { return 0; }
    bool draft_fused_after_window(const float*, int, const void*, const int32_t*, int64_t, void*, std::string& err) {
        err = "dflash2_poly: fused draft not implemented on this backend";
        return false;
    }
    void read_fused_draft(int32_t*, float*, int* = nullptr, int32_t* = nullptr) {}
#endif

    /// Pre-capture CUDA/HIP graphs for n_new = 0..kMaxRows on the fixed device buffer `taps_dev` (typically landing()).
    bool prepare(const float* taps_dev, std::string& err);

    /// One draft round:
    ///   - if n_new > 0 (1..kMaxRows): ingests `n_new` context rows from `taps_dev` at `[pos0, pos0 + n_new)`
    ///     and drafts a block starting at anchor position `s = pos0 + n_new`.
    ///   - if n_new == 0: drafts a block starting at anchor position `s = pos0` using already-ingested context.
    /// Writes `max_drafts()` token IDs and selector probabilities to `drafts` and `probs`.
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor,
               int32_t* drafts, float* probs, std::string& err);

    /// Split async draft API: launch graph on internal stream, then wait and read picks.
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err);
    bool draft_finish(int32_t* drafts, float* probs, std::string& err);

    /// One concurrent slot's request inside a batched Metal `draft_slots()` call.
    struct SlotDraftItem {
        int slot = 0;                ///< ring slot index in [0, n_slot_rings())
        const float* taps = nullptr; ///< [n_new][n_taps * N] fp32 on device (may be null if n_new == 0)
        int n_new = 0;               ///< new accepted context rows to ingest for this slot (0..kMaxRows)
        int64_t pos0 = 0;            ///< start position of taps if n_new > 0, else anchor position s
        int32_t anchor = 0;          ///< anchor token at position s = pos0 + n_new
        int32_t* drafts = nullptr;   ///< output [ndraft] drafted tokens
        float* probs = nullptr;      ///< output [ndraft] selector probabilities (may be null)
    };

    /// Lightweight per-slot private KV rings & batched multi-slot DFlash2 drafting (CUDA/HIP):
    /// Shares all drafter weights, head, codebooks, and streams across slots while giving each slot its own
    /// private KV ring (~10 MiB/slot on Qwen4 DFlash2).
    struct BatchSlotItem {
        int slot = 0;                     ///< KV ring slot index in [0, num_slot_rings())
        const float* taps_dev = nullptr;  ///< optional per-slot device taps [n_new][n_taps * N] if !taps_in_batch
        int n_new = 0;                    ///< committed rows for this slot in this round (0..kMaxRows, or >kMaxRows)
        int64_t pos0 = 0;                 ///< position of first committed row (or anchor pos when n_new == 0)
        int32_t anchor = 0;               ///< last committed token (anchor at pos0 + n_new)
        int32_t* out_drafts = nullptr;    ///< receives kMaxDrafts entries (first nd populated, rest 0)
        float* out_probs = nullptr;       ///< optional; receives kMaxDrafts probabilities
        bool taps_in_batch = false;       ///< true when caller already gathered taps into batch_taps() at offset
    };

#if defined(STRATA_GPU_METAL)
    /// Allocate contiguous multi-slot KV rings (`n_slots` in 1..16; slot 0 aliases the default ring).
    bool init_slot_rings(int n_slots, std::string& err);
    int n_slot_rings() const;
    void reset_slot(int slot);
    bool copy_slot_ring(int from_slot, int to_slot, std::string& err);
    size_t slot_ring_bytes() const;
    bool save_slot_ring_host(int slot, void* host_dst, int32_t& epoch_out, std::string& err);
    bool load_slot_ring_host(int slot, const void* host_src, int32_t epoch_in, std::string& err);
    bool context_slot(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    /// Copy KV ring & epoch state from `from_slot` to `to_slot` (lazily allocating `to_slot` if > 0).
    bool copy_slot(int from_slot, int to_slot, std::string& err);
    /// Batched variant of copy_slot(): when `src_empty == true`, resets owned `to_slots` (0 blits, 0 allocs);
    /// otherwise allocates missing `to_slots`, enqueues all D2D copies on `cs`, and synchronizes once.
    bool copy_slot_many(int from_slot, const std::vector<int>& to_slots, bool src_empty, std::string& err);
    /// Rewind/truncate a slot's logical context position (clamps CoW shared-prefix split if attached).
    void truncate_slot(int slot, int64_t pos);
    /// Rewind/sanitize a slot's KV ring in place to logical position `pos <= synced` with zero VRAM
    /// allocation, preserving `[pos - actual_warm_out, pos)` and wiping trailing/stale tags `>= pos`
    /// without mutating any shared CoW prefix ring.
    bool rewind_slot(int slot, int64_t pos, int64_t synced, int64_t keep,
                     int64_t& actual_warm_out, std::string& err);
    /// Materialize a CoW shared-prefix view into `slot`'s private KV ring on demand (no-op if not CoW).
    bool materialize_slot(int slot, std::string& err);
    /// Diagnostics / unit tests: shared-prefix CoW refcount held by `slot` (0 if none).
    int debug_slot_cow_use_count(int slot) const;
    /// Diagnostics / unit tests: true when `slot` has an allocated private KV ring (`slot == 0` or lazily allocated).
    bool debug_slot_has_private_ring(int slot) const;
    /// Diagnostics / unit tests: CoW shared-prefix split boundary `pfx_s` for `slot` (0 if none).
    int32_t debug_slot_cow_pfx_s(int slot) const;
    /// Asynchronously enqueue `n` context rows into `slot`'s KV ring on `stream()` without syncing between slots
    /// or touching shared `h_meta` (uses per-slot device epoch + `ctx_batch` chunking).
    /// Call `flush_async()` once after enqueueing a wave; `context_wait()` / `draft_batch()` synchronizes before use.
    bool context_slot_async(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    /// Submit queued async context work on `stream()` immediately without blocking the host.
    void flush_async();
    /// Single-sequence draft against `slot`'s KV ring (delegates to cached single-slot path when slot == 0).
    bool draft_slot(int slot, const float* taps_dev, int n_new, int64_t pos0, int32_t anchor,
                    int32_t* drafts, float* probs, std::string& err);
    /// Lazily allocated [batch_landing_rows()][n_taps * N] device tap landing buffer for concurrent batch verify.
    float* batch_landing(std::string& err);
    int batch_landing_rows() const;
    /// Single-sync batched draft across `n_reqs` (1..kMaxBatchReqs) distinct slots: ingests each slot's newly
    /// accepted taps from `batch_taps_dev[req.row_off .. + req.n_new)` and drafts all `n_reqs` blocks together.
    bool draft_batch(const float* batch_taps_dev, const BatchSlotReq* reqs, int n_reqs,
                     int32_t* drafts_out, float* probs_out, int stride_drafts, std::string& err,
                     int max_drafts_override = 0);
    /// Single-sync batched mini-tree draft (M in [4, 6], max_width in [1, 2], max_branch_nodes <= 2)
    /// across `n_reqs` (1..kMaxBatchReqs) distinct slots without mutating tree_mode().
    bool draft_batch_mini_tree(const float* batch_taps_dev, const BatchSlotReq* reqs, int n_reqs,
                               int tree_m, int max_width, float tree_temp, float depth_decay,
                               int32_t* drafts_out, float* probs_out, int stride_drafts,
                               int* counts_out, PolyTreeSpec* trees_out, std::string& err,
                               int max_drafts_override = 0);
    /// Launch async speculative batch Step A context commit on dedicated `commit_cs` stream once `ev_after`
    /// fires, reading contiguous `batch_taps_dev[0..total_ctx-1]` directly into per-slot KV rings.
    bool commit_batch_after(void* ev_after, const float* batch_taps_dev, const BatchSlotReq* reqs, int n_reqs,
                            std::string& err);
    /// Launch async Tree16 Step-A1 precomputation (FC + hidden_norm + per-layer K/V projections into
    /// `kc_early`/`vc_early` scratch; zero KV ring/tag/epoch mutation) on `commit_cs` once `ev_after` fires.
    bool commit_batch_tree_step_a1_after(void* ev_after, const float* batch_taps_dev, int total_ctx,
                                         std::string& err);
    /// True iff an unconsumed Step-A1 tree precomputation for `batch_taps_dev` is pending on `commit_cs`.
    bool has_tree_step_a1_ready(const float* batch_taps_dev) const noexcept;
    /// Batched multi-slot context ingest + block forward + LM head + selector (reads all weights ONCE across `n_items` slots).
    bool draft_slots(const SlotDraftItem* items, int n_items, int ndraft_req, std::string& err);
    bool ensure_slot_rings(int, std::string& err) {
        err = "dflash2_poly: ensure_slot_rings not implemented on Metal";
        return false;
    }
    int num_slot_rings() const { return n_slot_rings(); }
    int slot_ring_limit() const noexcept { return kMaxSlotRings; }
    bool has_slot_ring(int slot) const { return debug_slot_has_private_ring(slot); }
    size_t debug_batch_slot_graph_count() const { return 0; }
    void set_active_slot(int) {}
    int active_slot() const { return 0; }
    float* batch_taps(std::string& err) {
        err = "dflash2_poly: batch_taps not implemented on Metal";
        return nullptr;
    }
    bool can_draft_slots(const BatchSlotItem*, int) const { return false; }
    bool draft_slots(const BatchSlotItem*, int, int, std::string& err) {
        err = "dflash2_poly: BatchSlotItem draft_slots not implemented on Metal";
        return false;
    }
    int batch_work_cap_slots() const { return 0; }
    size_t batch_work_vram_bytes() const { return 0; }
#elif !defined(STRATA_GPU_SYCL)
    bool init_slot_rings(int, std::string& err) { err = "dflash2_poly: multi-slot rings Metal-only"; return false; }
    int n_slot_rings() const { return num_slot_rings(); }
    int slot_ring_limit() const noexcept { return kMaxSlotRings; }
    size_t debug_batch_slot_graph_count() const;
    bool copy_slot(int from_slot, int to_slot, std::string& err);
    bool copy_slot_many(int from_slot, const std::vector<int>& to_slots, bool src_empty, std::string& err);
    bool context_slot_async(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
        return context_slot(slot, taps_dev, n, pos0, err);
    }
    void flush_async() {}
    bool draft_slot(int slot, const float* taps_dev, int n_new, int64_t pos0, int32_t anchor,
                    int32_t* drafts, float* probs, std::string& err);
    float* batch_landing(std::string& err);
    int batch_landing_rows() const;
    bool draft_batch(const float* batch_taps_dev, const BatchSlotReq* reqs, int n_reqs,
                     int32_t* drafts_out, float* probs_out, int stride_drafts, std::string& err,
                     int max_drafts_override = 0);
    bool draft_batch_mini_tree(const float*, const BatchSlotReq*, int, int, int, float, float,
                               int32_t*, float*, int, int*, PolyTreeSpec*, std::string& err, int = 0) {
        err = "dflash2_poly: multi-slot batch mini-tree draft not implemented on this backend";
        return false;
    }
    bool commit_batch_after(void*, const float*, const BatchSlotReq*, int, std::string& err) {
        err = "dflash2_poly: multi-slot batch early commit not implemented on this backend";
        return false;
    }
    bool commit_batch_tree_step_a1_after(void*, const float*, int, std::string& err) {
        err = "dflash2_poly: batch tree Step-A1 early commit not implemented on this backend";
        return false;
    }
    bool has_tree_step_a1_ready(const float*) const noexcept { return false; }
    bool draft_slots(const SlotDraftItem*, int, int, std::string& err) {
        err = "dflash2_poly: SlotDraftItem draft_slots Metal-only";
        return false;
    }
    bool ensure_slot_rings(int n_slots, std::string& err);
    int num_slot_rings() const;
    bool has_slot_ring(int slot) const;
    void set_active_slot(int slot);
    int active_slot() const;
    void reset_slot(int slot);
    bool copy_slot_ring(int from_slot, int to_slot, std::string& err);
    size_t slot_ring_bytes() const;
    bool save_slot_ring_host(int slot, void* host_dst, int32_t& epoch_out, std::string& err);
    bool load_slot_ring_host(int slot, const void* host_src, int32_t epoch_in, std::string& err);
    bool context_slot(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    float* batch_taps(std::string& err);
    bool can_draft_slots(const BatchSlotItem* items, int n_items) const;
    bool draft_slots(const BatchSlotItem* items, int n_items, int max_drafts, std::string& err);
    int batch_work_cap_slots() const;
    size_t batch_work_vram_bytes() const;
#else
    bool init_slot_rings(int, std::string& err) { err = "dflash2_poly: multi-slot rings not implemented on SYCL"; return false; }
    int n_slot_rings() const { return 1; }
    bool copy_slot(int, int, std::string& err) {
        err = "dflash2_poly: multi-slot batch draft not implemented on this backend";
        return false;
    }
    bool copy_slot_many(int from_slot, const std::vector<int>& to_slots, bool src_empty, std::string& err) {
        if (src_empty) {
            for (int to : to_slots) {
                if (to != from_slot) reset_slot(to);
            }
            return true;
        }
        for (int to : to_slots) {
            if (to == from_slot) continue;
            if (!copy_slot(from_slot, to, err)) return false;
        }
        return true;
    }
    bool context_slot_async(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
        return context_slot(slot, taps_dev, n, pos0, err);
    }
    void flush_async() {}
    bool draft_slot(int, const float*, int, int64_t, int32_t, int32_t*, float*, std::string& err) {
        err = "dflash2_poly: multi-slot batch draft not implemented on this backend";
        return false;
    }
    float* batch_landing(std::string& err) {
        err = "dflash2_poly: multi-slot batch draft not implemented on this backend";
        return nullptr;
    }
    int batch_landing_rows() const { return kBatchLandingRows; }
    bool draft_batch(const float*, const BatchSlotReq*, int, int32_t*, float*, int, std::string& err, int = 0) {
        err = "dflash2_poly: multi-slot batch draft not implemented on this backend";
        return false;
    }
    bool draft_batch_mini_tree(const float*, const BatchSlotReq*, int, int, int, float, float,
                               int32_t*, float*, int, int*, PolyTreeSpec*, std::string& err, int = 0) {
        err = "dflash2_poly: multi-slot batch mini-tree draft not implemented on this backend";
        return false;
    }
    bool commit_batch_after(void*, const float*, const BatchSlotReq*, int, std::string& err) {
        err = "dflash2_poly: multi-slot batch early commit not implemented on this backend";
        return false;
    }
    bool commit_batch_tree_step_a1_after(void*, const float*, int, std::string& err) {
        err = "dflash2_poly: batch tree Step-A1 early commit not implemented on this backend";
        return false;
    }
    bool has_tree_step_a1_ready(const float*) const noexcept { return false; }
    bool draft_slots(const SlotDraftItem*, int, int, std::string& err) {
        err = "dflash2_poly: draft_slots not implemented on SYCL";
        return false;
    }
    bool ensure_slot_rings(int, std::string& err) {
        err = "dflash2_poly: multi-slot rings not implemented on this backend";
        return false;
    }
    int num_slot_rings() const { return 1; }
    int slot_ring_limit() const noexcept { return 1; }
    bool has_slot_ring(int slot) const { return slot == 0 && loaded(); }
    size_t debug_batch_slot_graph_count() const { return 0; }
    void set_active_slot(int) {}
    int active_slot() const { return 0; }
    void reset_slot(int slot) { if (slot == 0) reset(); }
    bool copy_slot_ring(int, int, std::string& err) {
        err = "dflash2_poly: copy_slot_ring not implemented on this backend";
        return false;
    }
    size_t slot_ring_bytes() const { return 0; }
    bool save_slot_ring_host(int, void*, int32_t&, std::string& err) {
        err = "dflash2_poly: save_slot_ring_host not implemented on this backend";
        return false;
    }
    bool load_slot_ring_host(int, const void*, int32_t, std::string& err) {
        err = "dflash2_poly: load_slot_ring_host not implemented on this backend";
        return false;
    }
    bool context_slot(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
        return slot == 0 ? context(taps_dev, n, pos0, err) : false;
    }
    float* batch_taps(std::string& err) {
        err = "dflash2_poly: batch_taps not implemented on this backend";
        return nullptr;
    }
    bool can_draft_slots(const BatchSlotItem*, int) const { return false; }
    bool draft_slots(const BatchSlotItem*, int, int, std::string& err) {
        err = "dflash2_poly: draft_slots not implemented on this backend";
        return false;
    }
    int batch_work_cap_slots() const { return 0; }
    size_t batch_work_vram_bytes() const { return 0; }
#endif

#if defined(STRATA_GPU_METAL)
    /// Read-only UMA host view of the last completed `draft_batch()` selector inputs
    /// (`hsel`, `topval`, `toptok`, `pred_cb`, `succ_cb`). Returns `false` if unavailable.
    bool last_batch_selector_view(Df2BatchSelectorView& out) const;
#else
    bool last_batch_selector_view(Df2BatchSelectorView&) const { return false; }
#endif

#if !defined(STRATA_GPU_SYCL)
    /// Self-speculative 2nd-block extension (Wave 2A): immediately after a Block 1 draft at `pos_blk1` produced
    /// `anchor_blk2 = drafts1[B-2]`, runs a captured Block 2 at `pos_blk2 = pos_blk1 + (B - 1)` attending over
    /// real committed ring KV + Block 1's 70 KB speculative KV scratch (`spec_k`/`spec_v`, zero ring pollution!).
    /// Writes up to `max_drafts()` additional tokens/probs (extending horizon from B=8 to B=15).
    bool chain_supported() const;
    bool draft_chain(int64_t pos_blk2, int32_t anchor_blk2, int32_t* drafts2, float* probs2, std::string& err);
#else
    bool chain_supported() const { return false; }
    bool draft_chain(int64_t, int32_t, int32_t*, float*, std::string& err) {
        err = "dflash2_poly: chain draft not implemented on this backend";
        return false;
    }
#endif

#if !defined(STRATA_GPU_METAL)
    /// Opt-in STRATA_POLY_MEGA_GRAPH=1 API: device metadata already written on GPU by verify-tail kernel;
    /// waits on `verify_ev` + any in-flight early commit on `stream()` and launches the captured mega draft graph
    /// with zero host round-trip. Call `draft_finish()` (or `draft_discard_inflight()`) afterwards.
    bool draft_launch_mega(void* verify_ev, std::string& err);
    void draft_discard_inflight();
    int32_t* device_meta() const;
    int32_t epoch_value() const;
    bool uses_device_embed() const;
#else
    bool draft_launch_mega(void*, std::string&) { return false; }
    void draft_discard_inflight() {}
    int32_t* device_meta() const;
    int32_t epoch_value() const { return 0; }
    bool uses_device_embed() const { return false; }
#endif

    /// Limit candidate rows evaluated by the LM head / selector (`1..block_size-1`). Drops captured graphs if changed.
    void set_max_drafts(int n);
    int max_drafts() const;

#if !defined(STRATA_GPU_SYCL)
    /// Opt-in B<=8 Lattice-DDTree best-first speculative tree selector (STRATA_POLY_TREE=1; greedy T=0).
    void set_tree_mode(bool on, float temp = 1.0f, float depth_decay = 0.96f, int max_width = 4);
    bool tree_mode() const;
    /// Mapped pinned PolyTreeSpec populated by the last completed draft() / draft_finish() when tree_mode() is on.
    const PolyTreeSpec* last_tree() const;
#else
    void set_tree_mode(bool, float = 1.0f, float = 0.96f, int = 4) {}
    bool tree_mode() const { return false; }
    const PolyTreeSpec* last_tree() const { return nullptr; }
#endif

#if defined(STRATA_GPU_METAL)
    /// Opt-in B<=16 Apple10 solo speculative tree selector (STRATA_METAL_TREE_VERIFY=1; greedy T=0).
    void set_tree16_mode(bool on, int max_nodes = 8, float temp = 1.0f, float depth_decay = 0.96f, int max_width = 3,
                         int width_d0 = 0, int width_d1 = 0, int width_d2 = 0, int off_spine_permille = 0);
    bool tree16_mode() const;
    /// Mapped pinned PolyTreeSpec16 populated by the last completed draft() / draft_finish() when tree16_mode() is on.
    const PolyTreeSpec16* last_tree16() const;
#else
    void set_tree16_mode(bool, int = 8, float = 1.0f, float = 0.96f, int = 3,
                         int = 0, int = 0, int = 0, int = 0) {}
    bool tree16_mode() const { return false; }
    const PolyTreeSpec16* last_tree16() const { return nullptr; }
#endif

    /// Zero-copy UMA host view of the single-slot DFlash2 selector inputs populated by the latest
    /// completed `draft()` / `draft_slot()` call (Metal UMA only; empty on other backends).
    struct SoloDf2SelectorView {
        const float* hsel = nullptr;      ///< [ndraft][rank] fp32 selector hidden states
        const float* topval = nullptr;    ///< [ndraft][16] fp32 unary top-16 logits
        const int32_t* toptok = nullptr;  ///< [ndraft][16] int32 unary top-16 token IDs
        const void* pred_cb = nullptr;    ///< [vocab_size][rank] BF16 uint16_t or Q4_0 bytes
        const void* succ_cb = nullptr;    ///< [vocab_size][rank] BF16 uint16_t or Q4_0 bytes
        int64_t vocab_size = 0;
        int rank = 0;
        int ndraft = 0;
        float out_mult = 1.0f;
        float softcap = 0.0f;
        bool cb_q4 = false;

        bool valid() const noexcept {
            return hsel != nullptr && topval != nullptr && toptok != nullptr &&
                   pred_cb != nullptr && succ_cb != nullptr &&
                   vocab_size > 0 && rank > 0 && (rank & 31) == 0 && ndraft >= 1;
        }
    };
#if defined(STRATA_GPU_METAL)
    SoloDf2SelectorView solo_selector_view() const noexcept;
#else
    SoloDf2SelectorView solo_selector_view() const noexcept { return {}; }
#endif

    /// Toggle CUDA/HIP graph execution (enabled by default; useful for diagnostics / profiling).
    void set_graphs_enabled(bool on);

    // ---- Inspection & diagnostics ----
    bool loaded() const;
    bool bound() const;
    const Config& config() const;
    WeightQuant weight_quant() const;
    const char* weight_quant_name() const;
    bool codebook_q4() const;
    bool head_screen() const;
    int device() const;
    uint64_t vram_bytes() const;
    float* landing() const;   ///< fixed device buffer [kMaxRows][n_taps * N] for target layer taps
    void* stream() const;     ///< drafter's primary cudaStream_t / hipStream_t

    int n_taps() const { return (int) config().tap_layers.size(); }
    const std::vector<int>& tap_layers() const { return config().tap_layers; }
    int mask_token() const { return config().mask_token_id; }
    int block_size() const { return config().block_size; }
    int hidden_size() const { return config().hidden_size; }
    bool is_causal() const { return config().is_causal; }

    /// Diagnostics / unit tests: copy the final normalized block hidden states [block_size][N] of the last draft().
    bool debug_final_hidden(std::vector<float>& out, std::string& err);
    /// Diagnostics / unit tests: copy the top-16 candidate IDs and unary logits [max_drafts][16] of the last draft().
    bool debug_topk(std::vector<int32_t>& tok, std::vector<float>& val, std::string& err);

    /// Target-model tap helper: out[r * out_stride + i] = mean_{c < hc} R[(r * hc + c) * n_embd + i].
    static void tap_hc_mean(const float* hc_streams, float* out, int64_t out_stride,
                            int n_embd, int hc, int rows, void* stream);
    /// Target-model tap helper (single stream copy): out[r * out_stride + i] = src[r * src_stride + i].
    static void tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride,
                              int n_embd, int rows, void* stream);

    /// Timing counters (ms).
    double ms_draft = 0.0;
    double ms_gpu = 0.0;
    double ms_ctx = 0.0;
    double ms_capture = 0.0;
    double ms_head = 0.0;
    double ms_batch_slots = 0.0;
    int64_t rounds = 0;
    int64_t batch_calls = 0;
    int64_t batch_slot_rounds = 0;
    int64_t batch_slot_graph_captures = 0;
    int64_t batch_slot_graph_hits = 0;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Thread-local Leviathan stochastic draw bridge between Session (`main.cpp`) and `DFlash2Drafter` (`dflash2_poly.cu`).
/// Header-only (`inline`) so Metal/SYCL builds link cleanly without changing `Engine` or `Qwen4` signatures.
/// When `temperature <= 0.0f` (default), `DFlash2Drafter` takes the 100% byte-identical greedy path.
struct DFlash2DrawContext {
    // Request inputs (written by caller before Engine::draft):
    float temperature = 0.0f;   ///< 0 = greedy argmax; > 0 = sample drafts from top-16 at this draw temperature
    uint64_t seed = 0;
    uint64_t counter = 0;
    // Draft outputs (populated by DFlash2Drafter::draft_finish when temperature > 0):
    bool valid = false;
    int64_t pos = -1;
    int32_t anchor = -1;
    int n_drafts = 0;
    int top_k = DFlash2Drafter::kTopK;
    int32_t q_ids[DFlash2Drafter::kMaxBlockDrafts * DFlash2Drafter::kTopK] = {};
    float q_p[DFlash2Drafter::kMaxBlockDrafts * DFlash2Drafter::kTopK] = {};

    void clear() noexcept {
        temperature = 0.0f;
        seed = 0;
        counter = 0;
        valid = false;
        pos = -1;
        anchor = -1;
        n_drafts = 0;
        top_k = DFlash2Drafter::kTopK;
    }
};

inline DFlash2DrawContext& dflash2_draw_context() noexcept {
    thread_local DFlash2DrawContext ctx;
    return ctx;
}

/// Validate and sanitize a host-copied DFlash2 KV ring tag array (`kRing` int64 entries) for a snapshot
/// at logical position `pos` when the live ring is synced up to `synced >= pos`.
///
/// Counts the exact contiguous valid suffix `[pos - actual_warm, pos)` matching `(epoch << 32) | p`
/// up to `min(pos, keep, kRing)` tokens, then sweeps all `kRing` slots to wipe any trailing `[pos, synced)`
/// or earlier gapped/stale/wrong-epoch entries to `-1`. Returns `actual_warm`.
inline int64_t sanitize_df2_ring_tags_at_pos(int64_t* tag_host, int64_t pos, int64_t synced,
                                             int64_t keep, int32_t epoch) noexcept {
    constexpr int64_t kRing = DFlash2Drafter::kRing;
    if (!tag_host || pos <= 0 || synced < pos || keep <= 0 || epoch < 0) return 0;

    const int64_t max_len = std::min<int64_t>({pos, keep, kRing});
    const uint64_t ep_hi = uint64_t(uint32_t(epoch)) << 32;

    int64_t actual_warm = 0;
    for (int64_t back = 1; back <= max_len; ++back) {
        const int64_t p = pos - back;
        const int64_t expect = static_cast<int64_t>(ep_hi | (uint64_t(p) & 0xFFFFFFFFULL));
        if (tag_host[static_cast<size_t>(p % kRing)] != expect) break;
        ++actual_warm;
    }

    const int64_t lo = pos - actual_warm;
    for (int64_t slot = 0; slot < kRing; ++slot) {
        const int64_t raw = tag_host[static_cast<size_t>(slot)];
        if (raw == -1) continue;
        const uint64_t u = static_cast<uint64_t>(raw);
        const bool ep_ok = (u >> 32) == uint64_t(uint32_t(epoch));
        const int64_t tp = static_cast<int64_t>(u & 0xFFFFFFFFULL);
        const bool keep_entry = ep_ok && tp >= lo && tp < pos && (tp % kRing) == slot;
        if (!keep_entry) {
            tag_host[static_cast<size_t>(slot)] = -1;
        }
    }
    return actual_warm;
}

#if defined(STRATA_GPU_METAL)
namespace metal_detail {
/// Metal DFlash2 prefix KV ring host snapshot cache (STRATA_METAL_DF2_RING_CACHE; default ON on
/// verified apple10-64g+ and apple10-ultra-96g+ under autotune && !FORCE_M3, OFF elsewhere).
/// Fails closed with 0 B allocated on < 64 GiB unified memory Macs.
bool metal_df2_ring_cache_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_DF2_RING_CACHE (-1 = env default, 0 = off, 1 = on).
void set_metal_df2_ring_cache_for_test(int mode) noexcept;

/// Direct Metal dispatcher for `df2_select_batch_{bf16,q4}` with optional per-request Leviathan
/// `draw_meta` (`[n_reqs * 8]` int32) / `out_q_ids` (`[n_reqs * nd * 16]` int32) / `out_q_p` (`[n_reqs * nd * 16]` float).
/// When `draw_meta == nullptr`, dispatches the exact 7-resource greedy path (`has_draw_meta = 0`).
void dispatch_df2_select_batch_test(
    bool codebook_q4, const float* hsel, const float* topval, const int32_t* toptok,
    const void* pred_cb, const void* succ_cb, const int32_t* anchor_meta,
    int32_t* out_buf, int n_reqs, int64_t vocab_size, int rank, int nd,
    float out_mult, float softcap, void* stream,
    const int32_t* draw_meta = nullptr, int32_t* out_q_ids = nullptr, float* out_q_p = nullptr);

/// Direct Metal dispatcher for `df2_select_mini_tree_batch_{bf16,q4}` (M in [4, 6], max_branch_nodes <= 2).
void dispatch_df2_select_mini_tree_batch_test(
    bool codebook_q4, const float* hsel, const float* topval, const int32_t* toptok,
    const void* pred_cb, const void* succ_cb, const int32_t* anchor_meta,
    int32_t* out_buf, PolyTreeSpec* out_trees, int n_reqs, int64_t vocab_size,
    int rank, int nd, int tree_m, int max_width,
    float out_mult, float softcap, float tree_temp, float depth_decay, void* stream);

/// Direct Metal dispatcher for `df2_select_tree16_{bf16,q4}` (N in [2, 16], max_width in [2, 4]).
void dispatch_df2_select_tree16_test(
    bool codebook_q4, const float* hsel, const float* topval, const int32_t* toptok,
    const void* pred_cb, const void* succ_cb, const int32_t* anchor_tok,
    int32_t* out_tok, float* out_prob, PolyTreeSpec16* out_tree16, int64_t vocab_size,
    int rank, int rows, int max_width, int target_nodes,
    float out_mult, float softcap, float tree_temp, float depth_decay, void* stream,
    int width_d0 = 0, int width_d1 = 0, int width_d2 = 0, int off_spine_permille = 0,
    const int32_t* draw_meta = nullptr, int32_t* out_q_ids = nullptr, float* out_q_p = nullptr);

inline void dispatch_df2_select_tree16_test(
    bool codebook_q4, const float* hsel, const float* topval, const int32_t* toptok,
    const void* pred_cb, const void* succ_cb, const int32_t* anchor_tok,
    int32_t* out_tok, float* out_prob, PolyTreeSpec16* out_tree16, int64_t vocab_size,
    int rank, int rows, int max_width, int target_nodes,
    float out_mult, float softcap, float tree_temp, float depth_decay, void* stream,
    const int32_t* draw_meta, int32_t* out_q_ids = nullptr, float* out_q_p = nullptr) {
    dispatch_df2_select_tree16_test(
        codebook_q4, hsel, topval, toptok, pred_cb, succ_cb, anchor_tok,
        out_tok, out_prob, out_tree16, vocab_size, rank, rows, max_width, target_nodes,
        out_mult, softcap, tree_temp, depth_decay, stream,
        0, 0, 0, 0, draw_meta, out_q_ids, out_q_p);
}

/// Direct Metal dispatcher for `df2_select_{bf16,q4}` with optional Leviathan `draw_meta` / `out_q_ids` / `out_q_p`.
void dispatch_df2_select_test(
    bool codebook_q4, const float* hsel, const float* topval, const int32_t* toptok,
    const void* pred_cb, const void* succ_cb, const int32_t* anchor_tok,
    int32_t* out_tok, float* out_prob, int64_t vocab_size, int rank, int rows,
    float out_mult, float softcap, void* stream,
    const int32_t* draw_meta = nullptr, int32_t* out_q_ids = nullptr, float* out_q_p = nullptr);

/// Direct Metal dispatcher for `df2_select_tree_{bf16,q4}` with optional Leviathan `draw_meta` / `out_q_ids` / `out_q_p`.
void dispatch_df2_select_tree_test(
    bool codebook_q4, const float* hsel, const float* topval, const int32_t* toptok,
    const void* pred_cb, const void* succ_cb, const int32_t* anchor_tok,
    int32_t* out_tok, float* out_prob, PolyTreeSpec* out_tree, int64_t vocab_size,
    int rank, int rows, int max_width, float out_mult, float softcap,
    float tree_temp, float depth_decay, void* stream,
    const int32_t* draw_meta = nullptr, int32_t* out_q_ids = nullptr, float* out_q_p = nullptr);
}  // namespace metal_detail
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
/// True when opt-in CUDA cuBLAS BF16 TC DFlash2 context projection is enabled (STRATA_POLY_DF2_CTX_CUBLAS=1).
bool df2_ctx_cublas_enabled() noexcept;
/// Test override for STRATA_POLY_DF2_CTX_CUBLAS: -1 = read env/tier, 0 = force OFF, 1 = force ON.
void set_df2_ctx_cublas_for_test(int mode) noexcept;
/// True when CUDA B<=16 pipelined INT8 Tensor Core GEMM is enabled (active_cuda_tier_defaults().df2_b16_fast + test override).
bool df2_b16_fast_enabled() noexcept;
/// Test override for df2_b16_fast_enabled(): -1 = tier default, 0 = force OFF, 1 = force ON.
void set_df2_b16_fast_for_test(int mode) noexcept;
/// True when CUDA sm_80+ cp.async pipelined batched INT8 TC GEMM (32x64/64x64) + 512-row ctx batching is enabled
/// (active_cuda_tier_defaults().df2_ctx_batch_tc + test override; default ON strictly on verified sm89-24g-linux-resident Muse).
bool df2_ctx_batch_tc_enabled() noexcept;
/// Test override for df2_ctx_batch_tc_enabled(): -1 = tier default, 0 = force OFF, 1 = force ON.
void set_df2_ctx_batch_tc_for_test(int mode) noexcept;
#else
inline bool df2_ctx_cublas_enabled() noexcept { return false; }
inline void set_df2_ctx_cublas_for_test(int) noexcept {}
inline bool df2_b16_fast_enabled() noexcept { return false; }
inline void set_df2_b16_fast_for_test(int) noexcept {}
inline bool df2_ctx_batch_tc_enabled() noexcept { return false; }
inline void set_df2_ctx_batch_tc_for_test(int) noexcept {}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
namespace cuda_df2_test {

/// Direct CUDA unit-test dispatcher comparing `attn_part_tc_batch_kernel<KV_BF16>` + `attn_merge_batch_kernel`
/// against the per-item `attn_part_tc_kernel<KV_BF16>` + `attn_merge_kernel` loop.
bool dispatch_attn_tc_single(bool kv_bf16, const float* q, const void* kring, const void* vring,
                             const float* kblk, const float* vblk, const int32_t* anchor_pos,
                             const int64_t* tag, const int32_t* epoch_ptr, int ring_slots, int window,
                             int n_heads, int n_kv, int n_blk, int is_causal, float* part,
                             float* ao_out, void* stream, std::string& err);

bool dispatch_attn_tc_batch(bool kv_bf16, const float* q_all, const void* const* kring_host,
                            const void* const* vring_host, const int64_t* const* tag_host,
                            const float* kblk_all, const float* vblk_all, const int32_t* anchor_pos_all,
                            const int32_t* epoch_all, int n_items, int ring_slots, int window,
                            int n_heads, int n_kv, int n_blk, int is_causal, int sm_count,
                            float* part_all, size_t part_floats, float* ao_all, void* stream, std::string& err);

/// Direct CUDA unit-test dispatcher comparing `kv_ring_slots_indirect_kernel<KV_BF16>` against
/// `kv_ring_slots_kernel<KV_BF16>` (legacy by-value descriptor).
bool dispatch_kv_ring_slots(bool kv_bf16, bool indirect, const float* kin, const float* vin, const float* gk,
                            const int32_t* pos, const float* table, void* const* kring_host,
                            void* const* vring_host, int64_t* const* tag_host, const uint8_t* row_slot,
                            const int32_t* epochs, int n_items, int total_ctx, int ring_slots, int heads,
                            float eps, void* stream, std::string& err);

/// Direct CUDA unit-test dispatcher comparing `df2_batch_tc_detail::launch_df2_gemm_batch_tc` (when
/// `df2_ctx_batch_tc_enabled()` and preconditions hold) against legacy `gemm_batch_tc_kernel<Q4>`.
/// Sets `kernel_tag_out` to the launched kernel tag ("gemm{4,8}_batch_tc_{32x64,64x64}" or "gemm{4,8}_batch_tc_legacy").
bool dispatch_gemm_batch_tc(bool is_q4, int n_segs, const void* const* q_ptrs, const void* const* d_ptrs,
                            float* const* y_ptrs, const int* n_outs, const int8_t* xq, const float* xd,
                            int n_in, int ncols, void* stream, const char*& kernel_tag_out, std::string& err);

}  // namespace cuda_df2_test
#endif

}  // namespace strata::poly
