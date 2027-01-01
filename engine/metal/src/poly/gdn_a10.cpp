// metal/src/poly/gdn_a10.cpp - Opt-in Apple10 fused GDN decode + direct FP16 output for dense_a10 B.wo.
#include "gdn_a10.hpp"
#include "gdn_a10_fused.hpp"
#include "dense_a10.hpp"
#include "gr_a10_b32.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "moe_mpp.hpp"
#include "poly_env.hpp"
#include "poly_prof.hpp"
#include "poly_tree.hpp"
#include "quantized.hpp"
#include "qwen4_kernels.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_gdn_a10";
constexpr const char* kLibNameBf16 = "poly_gdn_a10_bf16";
constexpr const char* kLibNameCommitV2 = "poly_gdn_commit_v2";
constexpr const char* kLibNameCommitV2Bf16 = "poly_gdn_commit_v2_bf16";
constexpr const char* kLibNameAdjoint = "poly_gdn_adjoint";
constexpr const char* kLibNameAdjointBf16 = "poly_gdn_adjoint_bf16";
constexpr const char* kLibNameNax = "poly_gdn_a10_nax";
constexpr const char* kLibNameAdjointSeqs = "poly_gdn_adjoint_seqs";
constexpr const char* kLibNameAdjointSeqsBf16 = "poly_gdn_adjoint_seqs_bf16";
constexpr const char* kLibNameRoSeqsP8 = "poly_gdn_ro_seqs_p8";
constexpr const char* kKernelNameRoSeqsP8 = "q4_gdn_state_reg_ro_128_seqs_p8_f4";
constexpr const char* kKernelNameRoSeqsP8Lazy = "q4_gdn_state_reg_ro_128_seqs_p8_f4_lazy";
constexpr const char* kLibNameRoSeqsHalf = "poly_gdn_ro_seqs_half";
constexpr const char* kKernelNameRoSeqsS1 = "q4_gdn_conv_l2_gates_ro_seqs_s1";
constexpr const char* kKernelNameRoSeqsS3 = "q4_gdn_out_sigmoid_half_s3";
constexpr int kMaxVHeads = 64;
constexpr size_t kHeadDoneCount = 1024ULL;  // up to 16 seqs * 64 v_heads
constexpr size_t kHeadDoneBytes = kHeadDoneCount * sizeof(uint32_t);  // 4 KiB
constexpr size_t kHeadDoneWideCount = 64ULL * 64ULL;  // up to 64 seqs * 64 v_heads (allocated lazily)
constexpr size_t kHeadDoneWideBytes = kHeadDoneWideCount * sizeof(uint32_t);  // 16 KiB
constexpr uint32_t kHeadDonePadStride = 32u;  // 128 B Apple Silicon cacheline per head
constexpr size_t kHeadDonePaddedBytes =
    size_t(kMaxVHeads) * size_t(kHeadDonePadStride) * sizeof(uint32_t);  // 8 KiB (covers up to 64 solo heads)

std::atomic<int> g_override_gdn_a10{-1};
std::atomic<int> g_override_gdn_a10_seqs{-1};
std::atomic<int> g_override_gdn_commit_v2{-1};
std::atomic<int> g_override_gdn_a10_pad_head_done{-1};
std::atomic<int> g_override_gdn_a10_tree_adjoint{-1};
std::atomic<int> g_override_gdn_a10_nax_f32{-1};
std::atomic<bool> g_nax_f32_ready_probed{false};
std::atomic<int> g_override_gdn_a10_seqs_adjoint{-1};
std::atomic<int> g_override_gdn_state_bf16{-1};
std::atomic<int> g_override_gdn_ro_seqs_p8{-1};
std::atomic<int> g_override_gdn_lazy_commit{-1};
std::atomic<uint64_t> g_adjoint_dispatch_count{0};
std::atomic<uint64_t> g_nax_f32_dispatch_count{0};
std::atomic<uint64_t> g_adjoint_seqs_dispatch_count{0};
std::atomic<uint64_t> g_ro_seqs_p8_dispatch_count{0};
std::atomic<uint64_t> g_ro_seqs_to_half_dispatch_count{0};
std::atomic<int> g_ro_seqs_half_ready_state{-1};  // -1 = uncompiled, 0 = failed, 1 = ready
std::mutex g_ro_seqs_half_ready_mu;

bool gdn_a10_seqs_flag_on() noexcept {
    const int ov = g_override_gdn_a10_seqs.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_A10_SEQS");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gdn_a10_seqs;
}

bool gdn_commit_v2_flag_on() noexcept {
    const int ov = g_override_gdn_commit_v2.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_COMMIT_V2");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gdn_commit_v2;
}

struct GdnA10Args {
    const float* qkv_gate = nullptr;
    const float* beta_alpha = nullptr;
    const float* conv_w = nullptr;
    const float* past = nullptr;
    float* ro_raw_qkv = nullptr;
    float* ro_qkv = nullptr;
    float* ro_alpha = nullptr;
    float* ro_beta = nullptr;
    const float* dt = nullptr;
    const float* a_vec = nullptr;
    float* state = nullptr;
    const float* o_norm = nullptr;
    float* gated_io = nullptr;
    void* out_xh = nullptr;
    uint32_t* head_done = nullptr;
    const PolyTreeSpec16* d_tree = nullptr;
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t rows = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
    uint32_t head_done_stride = 1u;
};
static_assert(sizeof(GdnA10Args) == 152);

struct GdnA10RoSeqsArgs {
    const float* qkv_gate = nullptr;
    const float* beta_alpha = nullptr;
    const float* conv_w = nullptr;
    float* ro_raw_qkv = nullptr;
    float* ro_qkv = nullptr;
    float* ro_alpha = nullptr;
    float* ro_beta = nullptr;
    const float* dt = nullptr;
    const float* a_vec = nullptr;
    const float* o_norm = nullptr;
    float* gated_io = nullptr;
    void* out_xh = nullptr;
    uint32_t* head_done = nullptr;
    const void* past[Q4GdnRoSeqs::kMaxSeqs]{};
    const void* state[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t first[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t rows[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t total_rows = 0;
    int32_t n_seqs = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
};
static_assert(sizeof(GdnA10RoSeqsArgs) == 1664);
static_assert(sizeof(GdnA10RoSeqsArgs) < 4096);

static_assert(sizeof(PolyTreeSpec) == 160);
static_assert(offsetof(PolyTreeSpec, n) == 0);
static_assert(offsetof(PolyTreeSpec, is_linear) == 1);
static_assert(offsetof(PolyTreeSpec, parent) == 8);
static_assert(offsetof(PolyTreeSpec, depth) == 16);
static_assert(offsetof(PolyTreeSpec, branch_slot) == 24);
static_assert(offsetof(PolyTreeSpec, mask) == 32);
static_assert(offsetof(PolyTreeSpec, anc) == 48);
static_assert(offsetof(PolyTreeSpec, gdn_anc) == 112);
static_assert(offsetof(PolyTreeSpec, ple_anc) == 136);

struct GdnA10RoSeqsTreeArgs {
    const float* qkv_gate = nullptr;
    const float* beta_alpha = nullptr;
    const float* conv_w = nullptr;
    float* ro_raw_qkv = nullptr;
    float* ro_qkv = nullptr;
    float* ro_alpha = nullptr;
    float* ro_beta = nullptr;
    const float* dt = nullptr;
    const float* a_vec = nullptr;
    const float* o_norm = nullptr;
    float* gated_io = nullptr;
    void* out_xh = nullptr;
    uint32_t* head_done = nullptr;
    const void* past[Q4GdnRoSeqs::kMaxSeqs]{};
    const void* state[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t first[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t rows[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t total_rows = 0;
    int32_t n_seqs = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
    const PolyTreeSpec* d_trees = nullptr;
    int32_t tree_idx[Q4GdnRoSeqs::kMaxSeqs]{};
};
static_assert(sizeof(GdnA10RoSeqsTreeArgs) == 1928);
static_assert(sizeof(GdnA10RoSeqsTreeArgs) < 4096);
static_assert(offsetof(GdnA10RoSeqsTreeArgs, d_trees) == 1664);
static_assert(offsetof(GdnA10RoSeqsTreeArgs, tree_idx) == 1672);

struct GdnA10CommitV2Args {
    const void* layers = nullptr;
    uint64_t path_lo = 0;
    uint64_t path_hi = 0;
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t n_keep = 0;
    int32_t state_blocks = 0;
    int32_t use_path = 0;
    int32_t pad = 0;
};
static_assert(sizeof(GdnA10CommitV2Args) == 48);

static_assert(Q4GdnRoSeqs::kMaxSeqs == 64);

struct GdnRoSeqsP8Args {
    const float* ro_qkv = nullptr;
    const float* ro_alpha = nullptr;
    const float* ro_beta = nullptr;
    float* out = nullptr;
    const void* state[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t first[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t rows[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t n_seqs = 0;
    int32_t pad = 0;
};
static_assert(sizeof(GdnRoSeqsP8Args) == 1072);
static_assert(sizeof(GdnRoSeqsP8Args) < 4096);
static_assert(offsetof(GdnRoSeqsP8Args, state) == 32);
static_assert(offsetof(GdnRoSeqsP8Args, first) == 544);
static_assert(offsetof(GdnRoSeqsP8Args, rows) == 800);
static_assert(offsetof(GdnRoSeqsP8Args, v_heads) == 1056);

struct GdnRoSeqsP8LazyArgs {
    const float* ro_qkv = nullptr;
    const float* ro_alpha = nullptr;
    const float* ro_beta = nullptr;
    float* out = nullptr;
    const float* prev_qkv = nullptr;
    const float* prev_alpha = nullptr;
    const float* prev_beta = nullptr;
    void* state[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t first[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t rows[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t prev_first[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t prev_keep[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t n_seqs = 0;
    int32_t pad = 0;
};
static_assert(sizeof(GdnRoSeqsP8LazyArgs) == 1608);
static_assert(sizeof(GdnRoSeqsP8LazyArgs) < 4096);
static_assert(offsetof(GdnRoSeqsP8LazyArgs, state) == 56);
static_assert(offsetof(GdnRoSeqsP8LazyArgs, first) == 568);
static_assert(offsetof(GdnRoSeqsP8LazyArgs, rows) == 824);
static_assert(offsetof(GdnRoSeqsP8LazyArgs, prev_first) == 1080);
static_assert(offsetof(GdnRoSeqsP8LazyArgs, prev_keep) == 1336);
static_assert(offsetof(GdnRoSeqsP8LazyArgs, v_heads) == 1592);

inline void* map_metal_dev_ptr_or_self(const void* ptr) noexcept {
    if (!ptr) return nullptr;
    if (void* mp = gpu::metal_host_ptr(const_cast<void*>(ptr), 1)) return mp;
    return const_cast<void*>(ptr);
}

struct GdnRoSeqsS1Args {
    const float* qkv_gate = nullptr;
    const float* beta_alpha = nullptr;
    const float* conv_w = nullptr;
    float* ro_raw_qkv = nullptr;
    float* ro_qkv = nullptr;
    float* ro_alpha = nullptr;
    float* ro_beta = nullptr;
    const float* dt = nullptr;
    const float* a_vec = nullptr;
    const void* past[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t first[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t rows[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t s_dim = 0;
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t total_rows = 0;
    int32_t n_seqs = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
    int32_t pad = 0;
};
static_assert(sizeof(GdnRoSeqsS1Args) == 1128);
static_assert(sizeof(GdnRoSeqsS1Args) < 4096);
static_assert(offsetof(GdnRoSeqsS1Args, past) == 72);
static_assert(offsetof(GdnRoSeqsS1Args, first) == 584);
static_assert(offsetof(GdnRoSeqsS1Args, rows) == 840);
static_assert(offsetof(GdnRoSeqsS1Args, s_dim) == 1096);

struct GdnRoSeqsS3Args {
    const float* qkv_gate = nullptr;
    const float* o_norm = nullptr;
    const float* gated_in = nullptr;
    void* out_xh = nullptr;
    int32_t s_dim = 0;
    int32_t v_heads = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
};
static_assert(sizeof(GdnRoSeqsS3Args) == 48);

// Lazy process-lifetime 2.0 MiB FP16 scratch shared by Apple10 serial B.wo fusions (QSA & GDN, up to 256 x 4096)
// and multi-sequence RO adjoint GDN decode at total_rows in 33..64. Strictly 0 bytes allocated when both
// STRATA_METAL_A10_SERIAL_FUSE and R=33..64 adjoint paths are unused or on non-Apple10; never allocates inside capture.
struct GdnSerialXhScratch {
    static constexpr uint64_t kMaxElems = 1048576ULL;
    static constexpr size_t kBytes = 2097152ULL;

    std::mutex mu;
    std::atomic<void*> buf{nullptr};
    std::atomic<size_t> alloc_bytes{0};
    bool failed = false;

    ~GdnSerialXhScratch() {
        if (void* p = buf.load(std::memory_order_relaxed)) {
            gpu::device_synchronize();
            gpu::free_device(p);
        }
    }

    void* ensure(void* stream = nullptr) {
        if (void* p = buf.load(std::memory_order_acquire)) return p;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if (void* p = buf.load(std::memory_order_relaxed)) return p;
        if (failed) return nullptr;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, kBytes) != gpu::kSuccess || !p) {
            failed = true;
            return nullptr;
        }
        if ((reinterpret_cast<uintptr_t>(p) & 15ULL) != 0ULL) {
            gpu::free_device(p);
            failed = true;
            return nullptr;
        }
        alloc_bytes.store(kBytes, std::memory_order_relaxed);
        buf.store(p, std::memory_order_release);
        return p;
    }
};

GdnSerialXhScratch& gdn_serial_xh_scratch() {
    static GdnSerialXhScratch s;
    return s;
}

// Lazy, process-lifetime per-head arrival counter buffers (never freed mid-capture).
// - head_done: 4 KiB unpadded (used when STRATA_METAL_GDN_A10_PAD_HEAD_DONE=0 and by multi-seq RO_SEQS).
// - head_done_padded: 8 KiB 128B-cacheline-padded (stride 32 uint32s/head, allocated ONLY when
//   STRATA_METAL_GDN_A10_PAD_HEAD_DONE=1 on Apple10).
// 0 bytes allocated on non-Apple10 or when STRATA_METAL_GDN_A10=0 or STRATA_METAL_DENSE_A10=0.
struct GdnA10Scratch {
    std::mutex mu;
    std::atomic<void*> head_done{nullptr};
    std::atomic<void*> head_done_padded{nullptr};
    std::atomic<void*> head_done_wide{nullptr};
    std::vector<void*> orphaned;
    std::atomic<size_t> alloc_bytes{0};
    bool failed = false;
    bool padded_failed = false;
    bool wide_failed = false;

    ~GdnA10Scratch() {
        void* p0 = head_done.load(std::memory_order_relaxed);
        void* p1 = head_done_padded.load(std::memory_order_relaxed);
        void* p2 = head_done_wide.load(std::memory_order_relaxed);
        if (p0 || p1 || p2 || !orphaned.empty()) {
            gpu::device_synchronize();
            if (p0) gpu::free_device(p0);
            if (p1) gpu::free_device(p1);
            if (p2) gpu::free_device(p2);
            for (void* op : orphaned) {
                if (op) gpu::free_device(op);
            }
        }
    }

    void* ensure_buf(std::atomic<void*>& slot, bool& fail_flag, size_t bytes, void* stream) {
        if (void* p = slot.load(std::memory_order_acquire)) return p;
        if (stream && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if (void* p = slot.load(std::memory_order_relaxed)) return p;
        if (fail_flag) return nullptr;
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, bytes) != gpu::kSuccess || !p) {
            fail_flag = true;
            return nullptr;
        }
        bool zero_ok = false;
        if (void* hv = gpu::host_view(p)) {
            std::memset(hv, 0, bytes);
            zero_ok = true;
        } else {
            zero_ok = (gpu::memset_device(p, 0, bytes) == gpu::kSuccess);
        }
        alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
        if (!zero_ok) {
            // Keep allocation until process exit rather than freeing mid-stream.
            orphaned.push_back(p);
            fail_flag = true;
            return nullptr;
        }
        slot.store(p, std::memory_order_release);
        return p;
    }

    uint32_t* ensure(void* stream = nullptr) {
        return static_cast<uint32_t*>(ensure_buf(head_done, failed, kHeadDoneBytes, stream));
    }

    uint32_t* ensure_for(size_t need_count, void* stream = nullptr) {
        if (need_count <= kHeadDoneCount) return ensure(stream);
        if (need_count > kHeadDoneWideCount) return nullptr;
        return static_cast<uint32_t*>(ensure_buf(head_done_wide, wide_failed, kHeadDoneWideBytes, stream));
    }

    uint32_t* ensure_padded(void* stream = nullptr) {
        return static_cast<uint32_t*>(ensure_buf(head_done_padded, padded_failed, kHeadDonePaddedBytes, stream));
    }

    uint32_t* acquire_solo_head_done(void* stream, uint32_t& out_stride) {
        if (metal_detail::gdn_a10_pad_head_done_flag_on()) {
            if (uint32_t* p = ensure_padded(stream)) {
                out_stride = kHeadDonePadStride;
                return p;
            }
            if (void* p0 = head_done.load(std::memory_order_acquire)) {
                out_stride = 1u;
                return static_cast<uint32_t*>(p0);
            }
            return nullptr;
        }
        if (uint32_t* p = ensure(stream)) {
            out_stride = 1u;
            return p;
        }
        return nullptr;
    }
};

GdnA10Scratch& gdn_a10_scratch() {
    static GdnA10Scratch s;
    return s;
}

bool gdn_a10_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameBf16 : kLibName;
            const auto& src = bf16 ? metal_detail::gdn_a10_bf16_source() : metal_detail::gdn_a10_source();
            const char* k0 = bf16 ? "poly_a10_gdn_fused_ro_p8_bf16" : "poly_a10_gdn_fused_ro_p8";
            const char* k1 = bf16 ? "poly_a10_gdn_state_out_h_ro_p16_bf16" : "poly_a10_gdn_state_out_h_ro_p16";
            const char* k2 = bf16 ? "poly_a10_gdn_state_out_h_mut_p16_bf16" : "poly_a10_gdn_state_out_h_mut_p16";
            return strata::poly::metal_detail::pipeline(lib, src.c_str(), k0, err) != nullptr &&
                   strata::poly::metal_detail::pipeline(lib, src.c_str(), k1, err) != nullptr &&
                   strata::poly::metal_detail::pipeline(lib, src.c_str(), k2, err) != nullptr;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_commit_v2_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameCommitV2Bf16 : kLibNameCommitV2;
            const auto& src = bf16 ? metal_detail::gdn_a10_commit_v2_bf16_source()
                                   : metal_detail::gdn_a10_commit_v2_source();
            const char* kn = bf16 ? "q4_gdn_commit_all_layers_v2_kernel_bf16"
                                  : "q4_gdn_commit_all_layers_v2_kernel";
            auto* p = strata::poly::metal_detail::pipeline(lib, src.c_str(), kn, err, /*fast_math=*/true);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_a10_adjoint_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameAdjointBf16 : kLibNameAdjoint;
            const auto& src = bf16 ? metal_detail::gdn_a10_adjoint_bf16_source()
                                   : metal_detail::gdn_a10_adjoint_source();
            const char* k2 = bf16 ? "poly_a10_gdn_adjoint_s2_v2_p16_bf16"
                                  : "poly_a10_gdn_adjoint_s2_v2_p16";
            auto* p1 = strata::poly::metal_detail::pipeline(lib, src.c_str(),
                                            "poly_a10_gdn_conv_l2_gates_ro_tree16_tgsm", err, /*fast_math=*/true);
            auto* p2 = strata::poly::metal_detail::pipeline(lib, src.c_str(), k2, err, /*fast_math=*/true);
            return p1 != nullptr && gpu::metal::max_threads(p1) >= 128u &&
                   p2 != nullptr && gpu::metal::max_threads(p2) >= 128u;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_a10_adjoint_seqs_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameAdjointSeqsBf16 : kLibNameAdjointSeqs;
            const auto& src = bf16 ? metal_detail::gdn_a10_adjoint_seqs_bf16_source()
                                   : metal_detail::gdn_a10_adjoint_seqs_source();
            const char* k1 = bf16 ? "poly_a10_gdn_adjoint_seqs_s2_p1_bf16"
                                  : "poly_a10_gdn_adjoint_seqs_s2_p1";
            const char* k16 = bf16 ? "poly_a10_gdn_adjoint_seqs_s2_p16_bf16"
                                   : "poly_a10_gdn_adjoint_seqs_s2_p16";
            const char* k8 = bf16 ? "poly_a10_gdn_adjoint_seqs_s2_p8_bf16"
                                  : "poly_a10_gdn_adjoint_seqs_s2_p8";
            auto* ps1 = strata::poly::metal_detail::pipeline(lib, src.c_str(),
                                            "poly_a10_gdn_conv_l2_gates_ro_seqs_tree_tgsm", err, /*fast_math=*/true);
            auto* p1 = strata::poly::metal_detail::pipeline(lib, src.c_str(), k1, err, /*fast_math=*/true);
            auto* p16 = strata::poly::metal_detail::pipeline(lib, src.c_str(), k16, err, /*fast_math=*/true);
            auto* p8 = strata::poly::metal_detail::pipeline(lib, src.c_str(), k8, err, /*fast_math=*/true);
            return ps1 != nullptr && gpu::metal::max_threads(ps1) >= 128u &&
                   p1 != nullptr && gpu::metal::max_threads(p1) >= 128u &&
                   p16 != nullptr && gpu::metal::max_threads(p16) >= 128u &&
                   p8 != nullptr && gpu::metal::max_threads(p8) >= 128u;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_a10_nax_f32_ready() noexcept {
    static const bool ok = [] {
        g_nax_f32_ready_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const auto& src = metal_detail::gdn_a10_nax_source();
            auto* p = strata::poly::metal_detail::pipeline(
                kLibNameNax, src.c_str(), "poly_a10_gdn_adjoint_s2_nax_p4", err, /*fast_math=*/true);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_ro_seqs_p8_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::gdn_ro_seqs_p8_source();
            // CRITICAL: fast_math=false (MTL::MathModeSafe) is mandatory; fast_math=true regresses 2.15x on Apple10.
            auto* p = strata::poly::metal_detail::pipeline(
                kLibNameRoSeqsP8, src.c_str(), kKernelNameRoSeqsP8, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_ro_seqs_half_ready(void* stream = nullptr) noexcept {
    const int st = g_ro_seqs_half_ready_state.load(std::memory_order_acquire);
    if (st >= 0) return st != 0;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
    try {
        std::lock_guard<std::mutex> lk(g_ro_seqs_half_ready_mu);
        const int st2 = g_ro_seqs_half_ready_state.load(std::memory_order_relaxed);
        if (st2 >= 0) return st2 != 0;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
        std::string err;
        const auto& src = metal_detail::gdn_ro_seqs_half_source();
        auto* p1 = strata::poly::metal_detail::pipeline(
            kLibNameRoSeqsHalf, src.c_str(), kKernelNameRoSeqsS1, err, /*fast_math=*/false);
        auto* p3 = strata::poly::metal_detail::pipeline(
            kLibNameRoSeqsHalf, src.c_str(), kKernelNameRoSeqsS3, err, /*fast_math=*/false);
        const bool ok = p1 != nullptr && p3 != nullptr &&
                        gpu::metal::max_threads(p1) >= 128u &&
                        gpu::metal::max_threads(p3) >= 128u;
        g_ro_seqs_half_ready_state.store(ok ? 1 : 0, std::memory_order_release);
        return ok;
    } catch (...) {
        g_ro_seqs_half_ready_state.store(0, std::memory_order_release);
        return false;
    }
}

bool gdn_state_bf16_probe_ok() noexcept {
    static const bool ok = [] {
        static constexpr const char* kProbeSrc = R"(
#include <metal_stdlib>
using namespace metal;
kernel void poly_gdn_bf16_probe(device const bfloat4* in [[buffer(0)]],
                                device bfloat4* out [[buffer(1)]],
                                uint tid [[thread_position_in_grid]]) {
    float4 v = float4(in[tid]);
    out[tid] = bfloat4(v);
}
)";
        try {
            std::string err;
            return strata::poly::metal_detail::pipeline("poly_gdn_bf16_probe", kProbeSrc, "poly_gdn_bf16_probe", err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_a10_tree16_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameBf16 : kLibName;
            const auto& src = bf16 ? metal_detail::gdn_a10_bf16_source() : metal_detail::gdn_a10_source();
            const char* kn = bf16 ? "poly_a10_gdn_state_out_h_ro_tree16_p32_bf16"
                                  : "poly_a10_gdn_state_out_h_ro_tree16_p32";
            auto* p = strata::poly::metal_detail::pipeline(lib, src.c_str(), kn, err);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_a10_seqs_tree_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameBf16 : kLibName;
            const auto& src = bf16 ? metal_detail::gdn_a10_bf16_source() : metal_detail::gdn_a10_source();
            static constexpr const char* kTreeKernelsFp32[] = {
                "poly_a10_gdn_fused_ro_seqs_tree_p16",
                "poly_a10_gdn_fused_ro_seqs_tree_p32",
                "poly_a10_gdn_fused_ro_seqs_tree1_ct_p8",
                "poly_a10_gdn_fused_ro_seqs_tree2_p8",
            };
            static constexpr const char* kTreeKernelsBf16[] = {
                "poly_a10_gdn_fused_ro_seqs_tree_p16_bf16",
                "poly_a10_gdn_fused_ro_seqs_tree_p32_bf16",
                "poly_a10_gdn_fused_ro_seqs_tree1_ct_p8_bf16",
                "poly_a10_gdn_fused_ro_seqs_tree2_p8_bf16",
            };
            const char* const* ks = bf16 ? kTreeKernelsBf16 : kTreeKernelsFp32;
            for (int i = 0; i < 4; ++i) {
                auto* p = strata::poly::metal_detail::pipeline(lib, src.c_str(), ks[i], err);
                if (p == nullptr || gpu::metal::max_threads(p) < 128u) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_a10_shape_fits(int s_dim, int v_heads, int k_heads, int rows) noexcept {
    return s_dim == 128 && k_heads > 0 && v_heads > 0 && v_heads <= kMaxVHeads &&
           (v_heads % k_heads) == 0 && rows >= 1 && rows <= 32;
}

bool gdn_a10_seqs_shape_fits(int s_dim, int v_heads, int k_heads, int total_rows) noexcept {
    return s_dim == 128 && k_heads > 0 && v_heads > 0 && v_heads <= kMaxVHeads &&
           (v_heads % k_heads) == 0 && total_rows >= 1 && total_rows <= 512;
}

// Pure P=8 mini-tree kernel selector based solely on segs.rows[si] (ICB/batch_graph safe).
// Precondition: non-truncated canonical trees (dt_spec->n <= segs.rows[si] and branch_slot[u] < n_branch <= 2,
// as enforced by Engine::step_windows()). Any rooted tree with >= 2 nodes of out-degree >= 2 has >= 4 non-root
// edges (n >= 5), so max_srows <= 4 mathematically guarantees branch_slot[u] <= 0 without reading dynamic
// d_trees during ICB capture. Direct callers passing truncated 2-branch trees (segs.rows[si] < dt_spec->n with
// max_srows <= 4) must pass p_tiles = 16 or 32.
int select_gdn_a10_tree_p8_variant(const Q4GdnRoSeqs& segs) noexcept {
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return -1;
    int max_srows = 0;
    for (int si = 0; si < segs.n; ++si) {
        const int sr = segs.rows[si];
        if (sr < 1 || sr > 8) return -1;
        if (sr > max_srows) max_srows = sr;
    }
    return (max_srows <= 4) ? metal_detail::kTgsm1CtP8 : metal_detail::kTgsm2P8;
}

}  // namespace

namespace metal_detail {

const std::string& gdn_a10_source() {
    static const std::string src = read_source(STRATA_POLY_GDN_A10_SOURCE);
    return src;
}

const std::string& gdn_a10_commit_v2_source() {
    static const std::string src = std::string("#define STRATA_GDN_COMMIT_V2 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_adjoint_source() {
    static const std::string src = std::string("#define STRATA_GDN_ADJOINT 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_nax_source() {
    static const std::string src = read_source(STRATA_POLY_GDN_A10_NAX_SOURCE);
    return src;
}

const std::string& gdn_a10_bf16_source() {
    static const std::string src = std::string("#define STRATA_GDN_BF16 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_commit_v2_bf16_source() {
    static const std::string src =
        std::string("#define STRATA_GDN_COMMIT_V2 1\n#define STRATA_GDN_BF16 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_adjoint_bf16_source() {
    static const std::string src =
        std::string("#define STRATA_GDN_ADJOINT 1\n#define STRATA_GDN_BF16 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_adjoint_seqs_source() {
    static const std::string src = std::string("#define STRATA_GDN_ADJOINT_SEQS 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_adjoint_seqs_bf16_source() {
    static const std::string src =
        std::string("#define STRATA_GDN_ADJOINT_SEQS 1\n#define STRATA_GDN_BF16 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_ro_seqs_half_source() {
    static const std::string src = std::string("#define STRATA_GDN_RO_SEQS_HALF 1\n") + gdn_a10_source();
    return src;
}

size_t gdn_serial_xh_scratch_allocated_bytes() noexcept {
    return gdn_serial_xh_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

size_t gdn_a10_scratch_allocated_bytes() noexcept {
    return gdn_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

int parse_gdn_a10_mode_str(const char* raw) noexcept {
    if (!raw || !*raw) return 1;
    const std::string_view sv(raw);
    if (sv == "0" || sv == "off" || sv == "false" || sv == "no") return 0;
    if (sv == "2") return 2;
    if (sv == "16") return 16;
    if (sv == "1" || sv == "on" || sv == "true" || sv == "yes") return 1;
    return 0;
}

bool gdn_a10_pad_head_done_flag_on() noexcept {
    const int ov = g_override_gdn_a10_pad_head_done.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_A10_PAD_HEAD_DONE");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gdn_a10_pad_head_done;
}

bool gdn_a10_tree_adjoint_flag_on() noexcept {
    const int ov = g_override_gdn_a10_tree_adjoint.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_A10_TREE_ADJOINT");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gdn_a10_tree_adjoint;
}

bool gdn_a10_nax_f32_flag_on() noexcept {
    const int ov = g_override_gdn_a10_nax_f32.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_A10_NAX_F32");
    if (env >= 0) return env != 0;
    return !metal_detail::metal_force_m3_enabled() &&
           metal_detail::metal_tier_defaults_now().gdn_a10_nax_f32;
}

bool gdn_a10_nax_f32_ready_probed() noexcept {
    return g_nax_f32_ready_probed.load(std::memory_order_acquire);
}

bool gdn_a10_seqs_adjoint_flag_on() noexcept {
    const int ov = g_override_gdn_a10_seqs_adjoint.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_A10_SEQS_ADJOINT");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gdn_a10_seqs_adjoint;
}

bool gdn_state_bf16_flag_on() noexcept {
    const int ov = g_override_gdn_state_bf16.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_STATE_BF16") == 1;
    }();
    return env_on;
}

const std::string& gdn_ro_seqs_p8_source() {
    static const std::string src = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct GdnRoSeqsP8Args {
    device const float* ro_qkv;
    device const float* ro_alpha;
    device const float* ro_beta;
    device float* out;
    device const float* state[64];
    int first[64];
    int rows[64];
    int v_heads;
    int k_heads;
    int n_seqs;
    int pad;
};
static_assert(sizeof(GdnRoSeqsP8Args) == 1072, "GdnRoSeqsP8Args size mismatch");

// Apple10 vectorized P=8 (RPSG=4) float4 multi-sequence read-only GDN state kernel (s_dim == 128, FP32 state).
// Compiled strictly with fast_math=false (MTL::MathModeSafe); fast_math=true regresses 2.15x on Apple10.
kernel void q4_gdn_state_reg_ro_128_seqs_p8_f4(
    constant GdnRoSeqsP8Args& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int si = int(group.y);
    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int m = a.rows[si];
    if (m <= 0) return;

    const int n_head = a.v_heads;
    const int k_heads = a.k_heads;
    const int tg = int(group.x);
    const int h = tg >> 3;
    if (h >= n_head) return;
    const int p = tg & 7;
    const int hk = h % k_heads;
    const int j0 = p * 16 + int(sg) * 4;

    device const float* qkv = a.ro_qkv;
    device const float* decay = a.ro_alpha;
    device const float* share = a.ro_beta;
    device const float* s = a.state[si];
    device float* out = a.out;

    const ulong keys = 128ul * ulong(k_heads);
    const ulong d_inner = 128ul * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;

    float4 c[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const ulong mine = (ulong(h) * 128ul + ulong(j0 + r)) * 128ul;
        c[r] = reinterpret_cast<device const float4*>(s + mine)[lane];
    }

    const ulong q_off = ulong(hk) * 128ul + ulong(lane) * 4ul;
    const ulong k_off = keys + ulong(hk) * 128ul + ulong(lane) * 4ul;
    const ulong v_off = 2ul * keys + ulong(h) * 128ul + ulong(j0);
    const ulong out_h_j0 = ulong(h) * 128ul + ulong(j0);

    for (int t = 0; t < m; ++t) {
        const int row = first + t;
        device const float* x = qkv + ulong(row) * row_n;
        const float4 q4 = *reinterpret_cast<device const float4*>(x + q_off);
        const float4 k4 = *reinterpret_cast<device const float4*>(x + k_off);
        const float4 v4 = *reinterpret_cast<device const float4*>(x + v_off);
        const float dc = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sh = share[ulong(row) * ulong(n_head) + ulong(h)];

        float out_r[4];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const float sk = simd_sum(dot(c[r], k4)) * dc;
            const float dl = (v4[r] - sk) * sh;
            c[r] = fma(float4(dc), c[r], k4 * dl);
            out_r[r] = simd_sum(dot(c[r], q4));
        }
        if (lane == 0u) {
            *reinterpret_cast<device float4*>(out + ulong(row) * d_inner + out_h_j0) =
                float4(out_r[0], out_r[1], out_r[2], out_r[3]);
        }
    }
}

struct GdnRoSeqsP8LazyArgs {
    device const float* ro_qkv;
    device const float* ro_alpha;
    device const float* ro_beta;
    device float* out;
    device const float* prev_qkv;
    device const float* prev_alpha;
    device const float* prev_beta;
    device float* state[64];
    int first[64];
    int rows[64];
    int prev_first[64];
    int prev_keep[64];
    int v_heads;
    int k_heads;
    int n_seqs;
    int pad;
};
static_assert(sizeof(GdnRoSeqsP8LazyArgs) == 1608, "GdnRoSeqsP8LazyArgs size mismatch");
static_assert(sizeof(GdnRoSeqsP8LazyArgs) < 4096, "GdnRoSeqsP8LazyArgs exceeds Metal setBytes limit");
static_assert(__builtin_offsetof(GdnRoSeqsP8LazyArgs, state) == 56, "state offset mismatch");
static_assert(__builtin_offsetof(GdnRoSeqsP8LazyArgs, first) == 568, "first offset mismatch");
static_assert(__builtin_offsetof(GdnRoSeqsP8LazyArgs, rows) == 824, "rows offset mismatch");
static_assert(__builtin_offsetof(GdnRoSeqsP8LazyArgs, prev_first) == 1080, "prev_first offset mismatch");
static_assert(__builtin_offsetof(GdnRoSeqsP8LazyArgs, prev_keep) == 1336, "prev_keep offset mismatch");
static_assert(__builtin_offsetof(GdnRoSeqsP8LazyArgs, v_heads) == 1592, "v_heads offset mismatch");

// Apple10 vectorized P=8 (RPSG=4) float4 multi-sequence RO GDN kernel with fused lossless FP32 lazy commit.
// Compiled strictly with fast_math=false (MTL::MathModeSafe); stores committed S once before running RO scan.
kernel void q4_gdn_state_reg_ro_128_seqs_p8_f4_lazy(
    constant GdnRoSeqsP8LazyArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int si = int(group.y);
    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int m = a.rows[si];
    if (m <= 0) return;

    const int n_head = a.v_heads;
    const int k_heads = a.k_heads;
    const int tg = int(group.x);
    const int h = tg >> 3;
    if (h >= n_head) return;
    const int p = tg & 7;
    const int hk = h % k_heads;
    const int j0 = p * 16 + int(sg) * 4;

    device const float* qkv = a.ro_qkv;
    device const float* decay = a.ro_alpha;
    device const float* share = a.ro_beta;
    device float* s = a.state[si];
    device float* out = a.out;

    const ulong keys = 128ul * ulong(k_heads);
    const ulong d_inner = 128ul * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;

    float4 c[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const ulong mine = (ulong(h) * 128ul + ulong(j0 + r)) * 128ul;
        c[r] = reinterpret_cast<device const float4*>(s + mine)[lane];
    }

    const ulong q_off = ulong(hk) * 128ul + ulong(lane) * 4ul;
    const ulong k_off = keys + ulong(hk) * 128ul + ulong(lane) * 4ul;
    const ulong v_off = 2ul * keys + ulong(h) * 128ul + ulong(j0);
    const ulong out_h_j0 = ulong(h) * 128ul + ulong(j0);

    const int n_keep = a.prev_keep[si];
    if (n_keep > 0) {
        const int pfirst = a.prev_first[si];
        device const float* pqkv = a.prev_qkv;
        device const float* pdecay = a.prev_alpha;
        device const float* pshare = a.prev_beta;
        for (int step = 0; step < n_keep; ++step) {
            const int prow = pfirst + step;
            device const float* px = pqkv + ulong(prow) * row_n;
            const float4 pk4 = *reinterpret_cast<device const float4*>(px + k_off);
            const float4 pv4 = *reinterpret_cast<device const float4*>(px + v_off);
            const float pdc = pdecay[ulong(prow) * ulong(n_head) + ulong(h)];
            const float psh = pshare[ulong(prow) * ulong(n_head) + ulong(h)];

#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const float sk = simd_sum(dot(c[r], pk4)) * pdc;
                const float dl = (pv4[r] - sk) * psh;
                c[r] = fma(float4(pdc), c[r], pk4 * dl);
            }
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const ulong mine = (ulong(h) * 128ul + ulong(j0 + r)) * 128ul;
            reinterpret_cast<device float4*>(s + mine)[lane] = c[r];
        }
    }

    for (int t = 0; t < m; ++t) {
        const int row = first + t;
        device const float* x = qkv + ulong(row) * row_n;
        const float4 q4 = *reinterpret_cast<device const float4*>(x + q_off);
        const float4 k4 = *reinterpret_cast<device const float4*>(x + k_off);
        const float4 v4 = *reinterpret_cast<device const float4*>(x + v_off);
        const float dc = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sh = share[ulong(row) * ulong(n_head) + ulong(h)];

        float out_r[4];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const float sk = simd_sum(dot(c[r], k4)) * dc;
            const float dl = (v4[r] - sk) * sh;
            c[r] = fma(float4(dc), c[r], k4 * dl);
            out_r[r] = simd_sum(dot(c[r], q4));
        }
        if (lane == 0u) {
            *reinterpret_cast<device float4*>(out + ulong(row) * d_inner + out_h_j0) =
                float4(out_r[0], out_r[1], out_r[2], out_r[3]);
        }
    }
}
)MSL";
    return src;
}

bool gdn_ro_seqs_p8_flag_on() noexcept {
    const int ov = g_override_gdn_ro_seqs_p8.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_RO_SEQS_P8");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gdn_ro_seqs_p8;
}

bool gdn_a10_fused_ro_raw(int p_tiles, const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                          const float* past, float* ro_raw_qkv, float* ro_qkv,
                          float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                          const float* state, const float* o_norm, float* gated_io,
                          void* out_xh, uint32_t* head_done,
                          int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                          uint32_t head_done_stride, bool state_bf16) {
    if (p_tiles != 8 && p_tiles != 16) return false;
    if (head_done_stride < 1u || head_done_stride > 64u) return false;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows)) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !state || !o_norm || !gated_io || !out_xh || !head_done) {
        return false;
    }
    if (state_bf16 && !gdn_a10_ready(true)) return false;

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10Args a{};
    a.qkv_gate = qkv_gate;
    a.beta_alpha = beta_alpha;
    a.conv_w = conv_w;
    a.past = past;
    a.ro_raw_qkv = ro_raw_qkv;
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.state = const_cast<float*>(state);
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.rows = rows;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.head_done_stride = head_done_stride;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(v_heads) * size_t(head_done_stride);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b + 2ULL * qkv_b + 2ULL * ab_b + 2ULL * vh_b +
                               st_b + on_b + 2ULL * gated_b + xh_b;
        const uint64_t flops = 10ULL * uint64_t(rows) * uint64_t(conv_dim) +
                               6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(rows) * uint64_t(d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }

    const void* ptrs[15] = {
        qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
        dt, a_vec, state, o_norm, gated_io, out_xh, head_done,
    };
    const gpu::metal::Access modes[15] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::RW,
    };
    const size_t sizes[15] = {
        qg_b, ba_b, cw_b, past_b, qkv_b, qkv_b, ab_b, ab_b,
        vh_b, vh_b, st_b, on_b, gated_b, xh_b, hd_b,
    };

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    const char* kname = state_bf16
                            ? ((p_tiles == 8) ? "poly_a10_gdn_fused_ro_p8_bf16" : "poly_a10_gdn_fused_ro_p16_bf16")
                            : ((p_tiles == 8) ? "poly_a10_gdn_fused_ro_p8" : "poly_a10_gdn_fused_ro_p16");
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * p_tiles), 1u, 1u}, 128u,
             {ptrs, 15u, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_fused_ro_seqs_raw(int p_tiles, const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                               const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                               float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                               const float* o_norm, float* gated_io,
                               void* out_xh, uint32_t* head_done,
                               int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                               bool state_bf16) {
    if (p_tiles != 8 && p_tiles != 16) return false;
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return false;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return false;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io || !out_xh || !head_done) {
        return false;
    }
    if (state_bf16 && !gdn_a10_ready(true)) return false;

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10RoSeqsArgs a{};
    a.qkv_gate = qkv_gate;
    a.beta_alpha = beta_alpha;
    a.conv_w = conv_w;
    a.ro_raw_qkv = ro_raw_qkv;
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.n;
    a.conv_dim = conv_dim;
    a.eps = eps;

    for (int si = 0; si < segs.n; ++si) {
        const int first = segs.first[si];
        const int srows = segs.rows[si];
        if (first < 0 || srows < 1 || int64_t(first) + int64_t(srows) > int64_t(total_rows) ||
            !segs.past[si] || !segs.state[si]) {
            return false;
        }
        for (int sj = 0; sj < si; ++sj) {
            const int end_i = first + srows;
            const int end_j = segs.first[sj] + segs.rows[sj];
            if (!(end_i <= segs.first[sj] || end_j <= first)) return false;
        }

        void* dp = nullptr;
        void* ds = nullptr;
        if (gpu::host_device_pointer_raw(&dp, const_cast<float*>(segs.past[si])) != gpu::kSuccess || !dp ||
            gpu::host_device_pointer_raw(&ds, const_cast<float*>(segs.state[si])) != gpu::kSuccess || !ds) {
            return false;
        }
        a.first[si] = first;
        a.rows[si] = srows;
        a.past[si] = dp;
        a.state[si] = ds;
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(total_rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(segs.n) * size_t(v_heads);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b * uint64_t(segs.n) + 2ULL * qkv_b + 2ULL * ab_b +
                               2ULL * vh_b + st_b * uint64_t(segs.n) + on_b + 2ULL * gated_b + xh_b;
        const uint64_t flops = 10ULL * uint64_t(total_rows) * uint64_t(conv_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }

    constexpr size_t kMaxRes = 13 + 2 * Q4GdnRoSeqs::kMaxSeqs;
    const void* ptrs[kMaxRes]{};
    gpu::metal::Access modes[kMaxRes]{};
    size_t sizes[kMaxRes]{};
    size_t nr = 0;
    ptrs[nr] = qkv_gate;   modes[nr] = gpu::metal::Access::R;  sizes[nr++] = qg_b;
    ptrs[nr] = beta_alpha; modes[nr] = gpu::metal::Access::R;  sizes[nr++] = ba_b;
    ptrs[nr] = conv_w;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = cw_b;
    ptrs[nr] = ro_raw_qkv; modes[nr] = gpu::metal::Access::W;  sizes[nr++] = qkv_b;
    ptrs[nr] = ro_qkv;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = qkv_b;
    ptrs[nr] = ro_alpha;   modes[nr] = gpu::metal::Access::W;  sizes[nr++] = ab_b;
    ptrs[nr] = ro_beta;    modes[nr] = gpu::metal::Access::W;  sizes[nr++] = ab_b;
    ptrs[nr] = dt;         modes[nr] = gpu::metal::Access::R;  sizes[nr++] = vh_b;
    ptrs[nr] = a_vec;      modes[nr] = gpu::metal::Access::R;  sizes[nr++] = vh_b;
    ptrs[nr] = o_norm;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = on_b;
    ptrs[nr] = gated_io;   modes[nr] = gpu::metal::Access::RW; sizes[nr++] = gated_b;
    ptrs[nr] = out_xh;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = xh_b;
    ptrs[nr] = head_done;  modes[nr] = gpu::metal::Access::RW; sizes[nr++] = hd_b;
    // Register ORIGINAL host/device pointers so Metal ICB replay calls useResource() on every per-seq buffer.
    for (int si = 0; si < segs.n; ++si) {
        ptrs[nr] = segs.past[si];  modes[nr] = gpu::metal::Access::R; sizes[nr++] = past_b;
        ptrs[nr] = segs.state[si]; modes[nr] = gpu::metal::Access::R; sizes[nr++] = st_b;
    }

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    const char* kname = state_bf16
                            ? ((p_tiles == 8) ? "poly_a10_gdn_fused_ro_seqs_p8_bf16" : "poly_a10_gdn_fused_ro_seqs_p16_bf16")
                            : ((p_tiles == 8) ? "poly_a10_gdn_fused_ro_seqs_p8" : "poly_a10_gdn_fused_ro_seqs_p16");
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * p_tiles), uint32_t(segs.n), 1u}, 128u,
             {ptrs, nr, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_fused_ro_seqs_tree_variant_raw(int variant, const float* qkv_gate, const float* beta_alpha,
                                            const float* conv_w, const Q4GdnRoSeqs& segs,
                                            float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                            const float* dt, const float* a_vec,
                                            const float* o_norm, float* gated_io,
                                            void* out_xh, uint32_t* head_done,
                                            const PolyTreeSpec* d_trees, const int* seq_ids,
                                            int s_dim, int v_heads, int k_heads, int total_rows,
                                            float eps, void* stream, bool state_bf16) {
    const char* kname = nullptr;
    int p_tiles = 0;
    switch (variant) {
        case kTgsm2P16:
            kname = state_bf16 ? "poly_a10_gdn_fused_ro_seqs_tree_p16_bf16" : "poly_a10_gdn_fused_ro_seqs_tree_p16";
            p_tiles = 16;
            break;
        case kTgsm2P32:
            kname = state_bf16 ? "poly_a10_gdn_fused_ro_seqs_tree_p32_bf16" : "poly_a10_gdn_fused_ro_seqs_tree_p32";
            p_tiles = 32;
            break;
        case kTgsm1CtP8:
            kname = state_bf16 ? "poly_a10_gdn_fused_ro_seqs_tree1_ct_p8_bf16" : "poly_a10_gdn_fused_ro_seqs_tree1_ct_p8";
            p_tiles = 8;
            break;
        case kTgsm2P8:
            kname = state_bf16 ? "poly_a10_gdn_fused_ro_seqs_tree2_p8_bf16" : "poly_a10_gdn_fused_ro_seqs_tree2_p8";
            p_tiles = 8;
            break;
        default: return false;
    }
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return false;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return false;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io || !out_xh || !head_done || !d_trees) {
        return false;
    }
    if (state_bf16 && !gdn_a10_seqs_tree_ready(true)) return false;

    void* dp_trees = nullptr;
    if (gpu::host_device_pointer_raw(&dp_trees, const_cast<PolyTreeSpec*>(d_trees)) != gpu::kSuccess || !dp_trees) {
        return false;
    }

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10RoSeqsTreeArgs a{};
    a.qkv_gate = qkv_gate;
    a.beta_alpha = beta_alpha;
    a.conv_w = conv_w;
    a.ro_raw_qkv = ro_raw_qkv;
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.n;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.d_trees = static_cast<const PolyTreeSpec*>(dp_trees);

    int max_tree_idx = 0;
    for (int si = 0; si < segs.n; ++si) {
        const int first = segs.first[si];
        const int srows = segs.rows[si];
        if (first < 0 || srows < 1 || srows > 8 ||
            int64_t(first) + int64_t(srows) > int64_t(total_rows) || !segs.past[si] || !segs.state[si]) {
            return false;
        }
        const int tidx = seq_ids ? seq_ids[si] : si;
        if (tidx < 0) return false;
        if (tidx > max_tree_idx) max_tree_idx = tidx;

        for (int sj = 0; sj < si; ++sj) {
            const int end_i = first + srows;
            const int end_j = segs.first[sj] + segs.rows[sj];
            if (!(end_i <= segs.first[sj] || end_j <= first)) return false;
        }

        void* dp = nullptr;
        void* ds = nullptr;
        if (gpu::host_device_pointer_raw(&dp, const_cast<float*>(segs.past[si])) != gpu::kSuccess || !dp ||
            gpu::host_device_pointer_raw(&ds, const_cast<float*>(segs.state[si])) != gpu::kSuccess || !ds) {
            return false;
        }
        a.first[si] = first;
        a.rows[si] = srows;
        a.past[si] = dp;
        a.state[si] = ds;
        a.tree_idx[si] = tidx;
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(total_rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(segs.n) * size_t(v_heads);
    const size_t trees_b = (static_cast<size_t>(max_tree_idx) + 1u) * sizeof(PolyTreeSpec);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b * uint64_t(segs.n) + 2ULL * qkv_b + 2ULL * ab_b +
                               2ULL * vh_b + st_b * uint64_t(segs.n) + on_b + 2ULL * gated_b + xh_b + trees_b;
        const uint64_t flops = 10ULL * uint64_t(total_rows) * uint64_t(conv_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }

    constexpr size_t kMaxRes = 14 + 2 * Q4GdnRoSeqs::kMaxSeqs;
    const void* ptrs[kMaxRes]{};
    gpu::metal::Access modes[kMaxRes]{};
    size_t sizes[kMaxRes]{};
    size_t nr = 0;
    ptrs[nr] = qkv_gate;   modes[nr] = gpu::metal::Access::R;  sizes[nr++] = qg_b;
    ptrs[nr] = beta_alpha; modes[nr] = gpu::metal::Access::R;  sizes[nr++] = ba_b;
    ptrs[nr] = conv_w;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = cw_b;
    ptrs[nr] = ro_raw_qkv; modes[nr] = gpu::metal::Access::W;  sizes[nr++] = qkv_b;
    ptrs[nr] = ro_qkv;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = qkv_b;
    ptrs[nr] = ro_alpha;   modes[nr] = gpu::metal::Access::W;  sizes[nr++] = ab_b;
    ptrs[nr] = ro_beta;    modes[nr] = gpu::metal::Access::W;  sizes[nr++] = ab_b;
    ptrs[nr] = dt;         modes[nr] = gpu::metal::Access::R;  sizes[nr++] = vh_b;
    ptrs[nr] = a_vec;      modes[nr] = gpu::metal::Access::R;  sizes[nr++] = vh_b;
    ptrs[nr] = o_norm;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = on_b;
    ptrs[nr] = gated_io;   modes[nr] = gpu::metal::Access::RW; sizes[nr++] = gated_b;
    ptrs[nr] = out_xh;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = xh_b;
    ptrs[nr] = head_done;  modes[nr] = gpu::metal::Access::RW; sizes[nr++] = hd_b;
    // Register ORIGINAL host/device pointers so Metal ICB replay calls useResource() on every buffer.
    ptrs[nr] = d_trees;    modes[nr] = gpu::metal::Access::R;  sizes[nr++] = trees_b;
    for (int si = 0; si < segs.n; ++si) {
        ptrs[nr] = segs.past[si];  modes[nr] = gpu::metal::Access::R; sizes[nr++] = past_b;
        ptrs[nr] = segs.state[si]; modes[nr] = gpu::metal::Access::R; sizes[nr++] = st_b;
    }

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * p_tiles), uint32_t(segs.n), 1u}, 128u,
             {ptrs, nr, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_fused_ro_seqs_tree_raw(int p_tiles, const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                    const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                    float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                    const float* o_norm, float* gated_io,
                                    void* out_xh, uint32_t* head_done,
                                    const PolyTreeSpec* d_trees, const int* seq_ids,
                                    int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                                    bool state_bf16) {
    int variant = -1;
    if (p_tiles == 8) {
        variant = select_gdn_a10_tree_p8_variant(segs);
        if (variant < 0) return false;
    } else if (p_tiles == 16) {
        variant = kTgsm2P16;
    } else if (p_tiles == 32) {
        variant = kTgsm2P32;
    } else {
        return false;
    }
    return gdn_a10_fused_ro_seqs_tree_variant_raw(variant, qkv_gate, beta_alpha, conv_w, segs,
                                                  ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec,
                                                  o_norm, gated_io, out_xh, head_done, d_trees, seq_ids,
                                                  s_dim, v_heads, k_heads, total_rows, eps, stream, state_bf16);
}

bool gdn_a10_state_out_h_raw(bool ro, const float* qkv_gate, const float* qkv,
                             const float* alpha, const float* beta, float* state,
                             const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                             int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                             uint32_t head_done_stride, bool state_bf16) {
    if (head_done_stride < 1u || head_done_stride > 64u) return false;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows)) return false;
    if (!qkv_gate || !qkv || !alpha || !beta || !state || !o_norm || !gated_io || !out_xh || !head_done) {
        return false;
    }
    if (state_bf16 && !gdn_a10_ready(true)) return false;

    constexpr int kP = 16;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10Args a{};
    a.qkv_gate = qkv_gate;
    a.ro_qkv = const_cast<float*>(qkv);
    a.ro_alpha = const_cast<float*>(alpha);
    a.ro_beta = const_cast<float*>(beta);
    a.state = state;
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.rows = rows;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.head_done_stride = head_done_stride;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(v_heads) * size_t(head_done_stride);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = (ro ? st_b : 2ULL * st_b) + qkv_b + 2ULL * ab_b + qg_b + on_b + 2ULL * gated_b + xh_b;
        const uint64_t flops = 6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(rows) * uint64_t(d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }

    const void* ptrs[9] = {qkv_gate, qkv, alpha, beta, state, o_norm, gated_io, out_xh, head_done};
    const gpu::metal::Access modes[9] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        ro ? gpu::metal::Access::R : gpu::metal::Access::RW,
        gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::RW,
    };
    const size_t sizes[9] = {qg_b, qkv_b, ab_b, ab_b, st_b, on_b, gated_b, xh_b, hd_b};

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    const char* kname = state_bf16
                            ? (ro ? "poly_a10_gdn_state_out_h_ro_p16_bf16" : "poly_a10_gdn_state_out_h_mut_p16_bf16")
                            : (ro ? "poly_a10_gdn_state_out_h_ro_p16" : "poly_a10_gdn_state_out_h_mut_p16");
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * kP), 1u, 1u}, 128u,
             {ptrs, 9u, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_state_out_h_ro_tree16_raw(const float* qkv_gate, const float* qkv,
                                       const float* alpha, const float* beta, const float* state,
                                       const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                                       const PolyTreeSpec16* d_tree,
                                       int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                       uint32_t head_done_stride, bool state_bf16) {
    if (head_done_stride < 1u || head_done_stride > 64u) return false;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows) || rows > 16) return false;
    if (!qkv_gate || !qkv || !alpha || !beta || !state || !o_norm || !gated_io || !out_xh || !head_done || !d_tree) {
        return false;
    }
    if (state_bf16 && !gdn_a10_tree16_ready(true)) return false;

    constexpr int kP = 32;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10Args a{};
    a.qkv_gate = qkv_gate;
    a.ro_qkv = const_cast<float*>(qkv);
    a.ro_alpha = const_cast<float*>(alpha);
    a.ro_beta = const_cast<float*>(beta);
    a.state = const_cast<float*>(state);
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.d_tree = d_tree;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.rows = rows;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.head_done_stride = head_done_stride;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(v_heads) * size_t(head_done_stride);
    const size_t tree_b = sizeof(PolyTreeSpec16);

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = st_b + qkv_b + 2ULL * ab_b + qg_b + on_b + 2ULL * gated_b + xh_b + tree_b;
        const uint64_t flops = 6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(rows) * uint64_t(d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }

    const void* ptrs[10] = {qkv_gate, qkv, alpha, beta, state, o_norm, gated_io, out_xh, head_done, d_tree};
    const gpu::metal::Access modes[10] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W,
        gpu::metal::Access::RW, gpu::metal::Access::R,
    };
    const size_t sizes[10] = {qg_b, qkv_b, ab_b, ab_b, st_b, on_b, gated_b, xh_b, hd_b, tree_b};

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    const char* kname = state_bf16 ? "poly_a10_gdn_state_out_h_ro_tree16_p32_bf16"
                                   : "poly_a10_gdn_state_out_h_ro_tree16_p32";
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * kP), 1u, 1u}, 128u,
             {ptrs, 10u, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_commit_all_layers_v2_dispatch(const void* dev_layers, uint64_t path_lo, uint64_t path_hi,
                                           int n_layers, int s_dim, int v_heads, int k_heads, int n_keep,
                                           bool use_path, const void* const* refs, const uint8_t* modes,
                                           size_t n_refs, void* stream, bool state_bf16) {
    if (!dev_layers || n_layers <= 0 || n_keep <= 0 || s_dim != 128 || v_heads <= 0 || k_heads <= 0 ||
        (k_heads & 3) != 0 || (v_heads & 3) != 0 || (v_heads % k_heads) != 0) {
        return false;
    }
    if (use_path && n_keep > 16) return false;
    if (!gdn_commit_v2_ready(state_bf16)) return false;

    const int conv_heads = 2 * k_heads + v_heads;
    const int state_blocks = v_heads * 8;
    const int conv_blocks = (conv_heads + 3) / 4;

    GdnA10CommitV2Args a{};
    a.layers = dev_layers;
    a.path_lo = path_lo;
    a.path_hi = path_hi;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.n_keep = n_keep;
    a.state_blocks = state_blocks;
    a.use_path = use_path ? 1 : 0;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t st_b = (state_bf16 ? 2ULL : 4ULL) * uint64_t(n_layers) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, 2ULL * st_b,
                                    4ULL * uint64_t(n_layers) * uint64_t(n_keep) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim));
    }
    const char* lib = state_bf16 ? kLibNameCommitV2Bf16 : kLibNameCommitV2;
    const auto& src = state_bf16 ? gdn_a10_commit_v2_bf16_source() : gdn_a10_commit_v2_source();
    const char* kn = state_bf16 ? "q4_gdn_commit_all_layers_v2_kernel_bf16" : "q4_gdn_commit_all_layers_v2_kernel";
    dispatch(lib, src, kn, a, stream,
             {uint32_t(state_blocks + conv_blocks), uint32_t(n_layers), 1u}, 128u,
             {refs, n_refs, true, nullptr, reinterpret_cast<const gpu::metal::Access*>(modes), nullptr},
             0u, /*fast_math=*/true);
    return true;
}

namespace {

inline bool is_aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool is_aligned8(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

}  // namespace

bool gdn_a10_adjoint_tree16_raw(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                const float* past, float* ro_raw_qkv, float* ro_qkv,
                                float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                const float* state, const float* o_norm, float* gated_io,
                                void* out_xh, uint32_t* head_done, const PolyTreeSpec16* d_tree,
                                int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                uint32_t head_done_stride, bool state_bf16) {
    if (head_done_stride < 1u || head_done_stride > 64u) return false;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows) || rows > 16) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !state || !o_norm || !gated_io || !out_xh || !head_done) {
        return false;
    }
    // Validate 16B alignment for Stage-2 float4/half4 accesses (and 8B for bfloat4 state) BEFORE dispatching Stage 1.
    const bool st_ok = state_bf16 ? is_aligned8(state) : is_aligned16(state);
    if (!is_aligned16(qkv_gate) || !is_aligned16(ro_qkv) || !st_ok ||
        !is_aligned16(o_norm) || !is_aligned16(gated_io) || !is_aligned16(out_xh)) {
        return false;
    }
    const bool use_nax_f32 =
        !state_bf16 && rows >= 4 && rows <= 16 && metal_gdn_a10_nax_f32_enabled();
    if (!use_nax_f32 && rows <= 8 &&
        gdn_a10_fused_solo_try(qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv,
                               ro_alpha, ro_beta, dt, a_vec, state, o_norm, gated_io,
                               out_xh, head_done, d_tree, s_dim, v_heads, k_heads,
                               rows, eps, stream, head_done_stride, state_bf16)) {
        g_adjoint_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);
        return true;
    }
    if (!gdn_a10_adjoint_ready(state_bf16)) return false;
    g_adjoint_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10Args a{};
    a.qkv_gate = qkv_gate;
    a.beta_alpha = beta_alpha;
    a.conv_w = conv_w;
    a.past = past;
    a.ro_raw_qkv = ro_raw_qkv;
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.state = const_cast<float*>(state);
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.d_tree = d_tree;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.rows = rows;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.head_done_stride = head_done_stride;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(v_heads) * size_t(head_done_stride);
    const size_t tree_b = sizeof(PolyTreeSpec16);

    const char* lib = state_bf16 ? kLibNameAdjointBf16 : kLibNameAdjoint;
    const auto& src = state_bf16 ? gdn_a10_adjoint_bf16_source() : gdn_a10_adjoint_source();
    const char* s2_name = state_bf16 ? "poly_a10_gdn_adjoint_s2_v2_p16_bf16" : "poly_a10_gdn_adjoint_s2_v2_p16";

    // Dispatch 1: Stage-1 TGSM conv4 + SiLU + L2 + gates (no vr[16] stack spill).
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b + 2ULL * qkv_b + 2ULL * ab_b + 2ULL * vh_b +
                               (d_tree ? tree_b : 0ULL);
        const uint64_t flops = 10ULL * uint64_t(rows) * uint64_t(conv_dim);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }
    const void* s1_ptrs[11] = {
        qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec, d_tree,
    };
    const gpu::metal::Access s1_modes[11] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
    };
    const size_t s1_sizes[11] = {qg_b, ba_b, cw_b, past_b, qkv_b, qkv_b, ab_b, ab_b, vh_b, vh_b, tree_b};
    dispatch(lib, src, "poly_a10_gdn_conv_l2_gates_ro_tree16_tgsm", a, stream,
             {uint32_t(conv_heads), 1u, 1u}, 128u,
             {s1_ptrs, d_tree ? 11u : 10u, true, nullptr, s1_modes, s1_sizes}, 0u, /*fast_math=*/true);

    // Dispatch 2: Stage-2 adjoint query back-propagation + zero-loop-barrier vec4 epilogue.
    // FP32 NAX matmul2d<16,16,32> P=4 path (STRATA_METAL_GDN_A10_NAX_F32; default ON on Apple10 Pro 64G+
    // non-Muse, opt-in elsewhere; takes precedence over fused solo for FP32 rows in [4, 8], rows in [4, 16] total).
    const int kP = use_nax_f32 ? 4 : 16;
    if (use_nax_f32) {
        g_nax_f32_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = st_b + qkv_b + 2ULL * ab_b + qg_b + on_b + 2ULL * gated_b + xh_b +
                               (d_tree ? tree_b : 0ULL);
        const uint64_t flops = 4ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(rows) * uint64_t(d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }
    const void* s2_ptrs[10] = {qkv_gate, ro_qkv, ro_alpha, ro_beta, state, o_norm, gated_io, out_xh, head_done, d_tree};
    const gpu::metal::Access s2_modes[10] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W,
        gpu::metal::Access::RW, gpu::metal::Access::R,
    };
    const size_t s2_sizes[10] = {qg_b, qkv_b, ab_b, ab_b, st_b, on_b, gated_b, xh_b, hd_b, tree_b};
    const char* s2_lib = use_nax_f32 ? kLibNameNax : lib;
    const auto& s2_src = use_nax_f32 ? gdn_a10_nax_source() : src;
    const char* s2_kname = use_nax_f32 ? "poly_a10_gdn_adjoint_s2_nax_p4" : s2_name;
    dispatch(s2_lib, s2_src, s2_kname, a, stream,
             {uint32_t(v_heads * kP), 1u, 1u}, 128u,
             {s2_ptrs, d_tree ? 10u : 9u, true, nullptr, s2_modes, s2_sizes}, 0u, /*fast_math=*/true);
    return true;
}

bool gdn_a10_adjoint_seqs_raw(int p_tiles, bool state_bf16,
                              const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                              float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                              const float* o_norm, float* gated_io,
                              void* out_xh, uint32_t* head_done,
                              const PolyTreeSpec* d_trees, const int* seq_ids,
                              int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream) {
    if (p_tiles != 1 && p_tiles != 8 && p_tiles != 16) return false;
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return false;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return false;
    if (p_tiles != 1 && size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !out_xh) {
        return false;
    }
    if (p_tiles != 1 && (!gated_io || !head_done)) return false;
    if (!is_aligned16(qkv_gate) || !is_aligned16(ro_qkv) || !is_aligned16(o_norm) || !is_aligned16(out_xh)) {
        return false;
    }
    if (p_tiles != 1 && !is_aligned16(gated_io)) return false;

    void* dp_trees = nullptr;
    if (d_trees != nullptr) {
        if (gpu::host_device_pointer_raw(&dp_trees, const_cast<PolyTreeSpec*>(d_trees)) != gpu::kSuccess || !dp_trees) {
            return false;
        }
    }

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10RoSeqsTreeArgs a{};
    a.qkv_gate = qkv_gate;
    a.beta_alpha = beta_alpha;
    a.conv_w = conv_w;
    a.ro_raw_qkv = ro_raw_qkv;
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.n;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.d_trees = static_cast<const PolyTreeSpec*>(dp_trees);

    int max_tree_idx = 0;
    for (int si = 0; si < segs.n; ++si) {
        const int first = segs.first[si];
        const int srows = segs.rows[si];
        if (first < 0 || srows < 1 || srows > 8 ||
            int64_t(first) + int64_t(srows) > int64_t(total_rows) || !segs.past[si] || !segs.state[si]) {
            return false;
        }
        const int tidx = d_trees ? (seq_ids ? seq_ids[si] : si) : 0;
        if (tidx < 0) return false;
        if (tidx > max_tree_idx) max_tree_idx = tidx;

        for (int sj = 0; sj < si; ++sj) {
            const int end_i = first + srows;
            const int end_j = segs.first[sj] + segs.rows[sj];
            if (!(end_i <= segs.first[sj] || end_j <= first)) return false;
        }

        void* dp = nullptr;
        void* ds = nullptr;
        if (gpu::host_device_pointer_raw(&dp, const_cast<float*>(segs.past[si])) != gpu::kSuccess || !dp ||
            gpu::host_device_pointer_raw(&ds, const_cast<float*>(segs.state[si])) != gpu::kSuccess || !ds) {
            return false;
        }
        if (state_bf16 ? (!is_aligned8(segs.state[si]) || !is_aligned8(ds))
                       : (!is_aligned16(segs.state[si]) || !is_aligned16(ds))) {
            return false;
        }
        a.first[si] = first;
        a.rows[si] = srows;
        a.past[si] = dp;
        a.state[si] = ds;
        a.tree_idx[si] = tidx;
    }

    if (!gdn_a10_adjoint_seqs_ready(state_bf16)) return false;
    g_adjoint_seqs_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);
    dense_i8_clear_prequant_for_x(out_xh);

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(total_rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(segs.n) * size_t(v_heads);
    const size_t trees_b = (static_cast<size_t>(max_tree_idx) + 1u) * sizeof(PolyTreeSpec);

    const char* lib = state_bf16 ? kLibNameAdjointSeqsBf16 : kLibNameAdjointSeqs;
    const auto& src = state_bf16 ? gdn_a10_adjoint_seqs_bf16_source() : gdn_a10_adjoint_seqs_source();
    const char* s2_name = state_bf16
                              ? ((p_tiles == 1) ? "poly_a10_gdn_adjoint_seqs_s2_p1_bf16"
                                                : ((p_tiles == 8) ? "poly_a10_gdn_adjoint_seqs_s2_p8_bf16"
                                                                  : "poly_a10_gdn_adjoint_seqs_s2_p16_bf16"))
                              : ((p_tiles == 1) ? "poly_a10_gdn_adjoint_seqs_s2_p1"
                                                : ((p_tiles == 8) ? "poly_a10_gdn_adjoint_seqs_s2_p8"
                                                                  : "poly_a10_gdn_adjoint_seqs_s2_p16"));

    // Dispatch 1: Stage-1 TGSM conv4 + SiLU + L2 + gates across all sequences.
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b * uint64_t(segs.n) + 2ULL * qkv_b + 2ULL * ab_b +
                               2ULL * vh_b + (d_trees ? trees_b : 0ULL);
        const uint64_t flops = 10ULL * uint64_t(total_rows) * uint64_t(conv_dim);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }
    constexpr size_t kMaxS1Res = 10 + Q4GdnRoSeqs::kMaxSeqs;
    const void* s1_ptrs[kMaxS1Res]{};
    gpu::metal::Access s1_modes[kMaxS1Res]{};
    size_t s1_sizes[kMaxS1Res]{};
    size_t s1_nr = 0;
    s1_ptrs[s1_nr] = qkv_gate;   s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = qg_b;
    s1_ptrs[s1_nr] = beta_alpha; s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = ba_b;
    s1_ptrs[s1_nr] = conv_w;     s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = cw_b;
    s1_ptrs[s1_nr] = ro_raw_qkv; s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = qkv_b;
    s1_ptrs[s1_nr] = ro_qkv;     s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = qkv_b;
    s1_ptrs[s1_nr] = ro_alpha;   s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = ab_b;
    s1_ptrs[s1_nr] = ro_beta;    s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = ab_b;
    s1_ptrs[s1_nr] = dt;         s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = vh_b;
    s1_ptrs[s1_nr] = a_vec;      s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = vh_b;
    if (d_trees) {
        s1_ptrs[s1_nr] = d_trees; s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = trees_b;
    }
    for (int si = 0; si < segs.n; ++si) {
        s1_ptrs[s1_nr] = segs.past[si]; s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = past_b;
    }
    dispatch(lib, src, "poly_a10_gdn_conv_l2_gates_ro_seqs_tree_tgsm", a, stream,
             {uint32_t(conv_heads), uint32_t(segs.n), 1u}, 128u,
             {s1_ptrs, s1_nr, true, nullptr, s1_modes, s1_sizes}, 0u, /*fast_math=*/true);

    // Dispatch 2: Stage-2 multi-sequence adjoint query back-propagation + register (P=1) or vec4 (P=8/16) epilogue.
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t bytes = st_b * uint64_t(segs.n) + qkv_b + 2ULL * ab_b + qg_b + on_b +
                               (p_tiles == 1 ? 0ULL : 2ULL * gated_b) + xh_b + (d_trees ? trees_b : 0ULL);
        const uint64_t flops = 4ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(d_inner);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnScan, bytes, flops);
    }
    constexpr size_t kMaxS2Res = 9 + Q4GdnRoSeqs::kMaxSeqs;
    const void* s2_ptrs[kMaxS2Res]{};
    gpu::metal::Access s2_modes[kMaxS2Res]{};
    size_t s2_sizes[kMaxS2Res]{};
    size_t s2_nr = 0;
    s2_ptrs[s2_nr] = qkv_gate;  s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = qg_b;
    s2_ptrs[s2_nr] = ro_qkv;    s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = qkv_b;
    s2_ptrs[s2_nr] = ro_alpha;  s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = ab_b;
    s2_ptrs[s2_nr] = ro_beta;   s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = ab_b;
    s2_ptrs[s2_nr] = o_norm;    s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = on_b;
    s2_ptrs[s2_nr] = out_xh;    s2_modes[s2_nr] = gpu::metal::Access::W;  s2_sizes[s2_nr++] = xh_b;
    if (p_tiles != 1) {
        s2_ptrs[s2_nr] = gated_io;  s2_modes[s2_nr] = gpu::metal::Access::RW; s2_sizes[s2_nr++] = gated_b;
        s2_ptrs[s2_nr] = head_done; s2_modes[s2_nr] = gpu::metal::Access::RW; s2_sizes[s2_nr++] = hd_b;
    }
    if (d_trees) {
        s2_ptrs[s2_nr] = d_trees; s2_modes[s2_nr] = gpu::metal::Access::R; s2_sizes[s2_nr++] = trees_b;
    }
    for (int si = 0; si < segs.n; ++si) {
        s2_ptrs[s2_nr] = segs.state[si]; s2_modes[s2_nr] = gpu::metal::Access::R; s2_sizes[s2_nr++] = st_b;
    }
    dispatch(lib, src, s2_name, a, stream,
             {uint32_t(v_heads * p_tiles), uint32_t(segs.n), 1u}, 128u,
             {s2_ptrs, s2_nr, true, nullptr, s2_modes, s2_sizes}, 0u, /*fast_math=*/true);
    return true;
}

uint64_t gdn_a10_adjoint_dispatch_count_for_test() noexcept {
    return g_adjoint_dispatch_count.load(std::memory_order_relaxed);
}

uint64_t gdn_a10_nax_f32_dispatch_count_for_test() noexcept {
    return g_nax_f32_dispatch_count.load(std::memory_order_relaxed);
}

uint64_t gdn_a10_adjoint_seqs_dispatch_count_for_test() noexcept {
    return g_adjoint_seqs_dispatch_count.load(std::memory_order_relaxed);
}

bool gdn_ro_seqs_p8_dispatch(const float* ro_qkv, const float* ro_alpha, const float* ro_beta,
                             const void* const* states, const int* first, const int* rows,
                             float* out, int s_dim, int v_heads, int k_heads, int n_seqs,
                             void* stream, const gpu::metal::Resources& res) {
    if (s_dim != 128 || v_heads <= 0 || k_heads <= 0 || n_seqs < 1 || n_seqs > Q4GdnRoSeqs::kMaxSeqs) {
        return false;
    }
    if (!ro_qkv || !ro_alpha || !ro_beta || !states || !first || !rows || !out) return false;
    if (!is_aligned16(ro_qkv) || !is_aligned16(out)) return false;

    GdnRoSeqsP8Args a{};
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.out = out;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.n_seqs = n_seqs;
    for (int si = 0; si < n_seqs; ++si) {
        if (!states[si] || !is_aligned16(states[si]) || first[si] < 0 || rows[si] < 1) {
            return false;
        }
        a.state[si] = states[si];
        a.first[si] = first[si];
        a.rows[si] = rows[si];
    }
    if (!gdn_ro_seqs_p8_ready()) return false;
    g_ro_seqs_p8_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);
    // CRITICAL: fast_math=false (MTL::MathModeSafe) is mandatory; fast_math=true regresses 2.15x on Apple10.
    dispatch(kLibNameRoSeqsP8, gdn_ro_seqs_p8_source(), kKernelNameRoSeqsP8, a, stream,
             {uint32_t(v_heads * 8), uint32_t(n_seqs), 1u}, 128u, res,
             /*threadgroup_bytes=*/0u, /*fast_math=*/false);
    return true;
}

bool gdn_ro_seqs_p8_lazy_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = gdn_ro_seqs_p8_source();
            // CRITICAL: fast_math=false (MTL::MathModeSafe) is mandatory for IEEE-safe FP32 state writes
            // and Apple10 throughput.
            auto* p = strata::poly::metal_detail::pipeline(
                kLibNameRoSeqsP8, src.c_str(), kKernelNameRoSeqsP8Lazy, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_ro_seqs_p8_lazy_dispatch(const float* ro_qkv, const float* ro_alpha, const float* ro_beta,
                                  const Q4GdnLazyPrev& prev,
                                  float* const* states, const int* first, const int* rows,
                                  float* out, int s_dim, int v_heads, int k_heads, int n_seqs,
                                  int total_rows, void* stream) {
    if (s_dim != 128 || v_heads <= 0 || k_heads <= 0 || (v_heads % k_heads) != 0 ||
        n_seqs < 1 || n_seqs > Q4GdnRoSeqs::kMaxSeqs || total_rows < 1 || total_rows > 512) {
        return false;
    }
    if (!ro_qkv || !ro_alpha || !ro_beta || !states || !first || !rows || !out) return false;
    if (!is_aligned16(ro_qkv) || !is_aligned16(out)) return false;

    GdnRoSeqsP8LazyArgs a{};
    a.ro_qkv = static_cast<const float*>(map_metal_dev_ptr_or_self(ro_qkv));
    a.ro_alpha = static_cast<const float*>(map_metal_dev_ptr_or_self(ro_alpha));
    a.ro_beta = static_cast<const float*>(map_metal_dev_ptr_or_self(ro_beta));
    a.out = static_cast<float*>(map_metal_dev_ptr_or_self(out));
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.n_seqs = n_seqs;
    if (!is_aligned16(a.ro_qkv) || !is_aligned16(a.out)) return false;

    int max_prev_row = 0;
    bool any_keep = false;
    for (int si = 0; si < n_seqs; ++si) {
        if (!states[si] || first[si] < 0 || rows[si] < 1 ||
            int64_t(first[si]) + int64_t(rows[si]) > int64_t(total_rows)) {
            return false;
        }
        const int pfirst = prev.first[si];
        const int pkeep = prev.keep[si];
        if (pfirst < 0 || pkeep < 0) return false;
        if (pkeep > 0) {
            any_keep = true;
            const int64_t pend = int64_t(pfirst) + int64_t(pkeep);
            if (pend > int64_t(INT32_MAX)) return false;
            if (int(pend) > max_prev_row) max_prev_row = int(pend);
        }
        void* ds = nullptr;
        if (gpu::host_device_pointer_raw(&ds, const_cast<float*>(states[si])) != gpu::kSuccess || !ds) {
            return false;
        }
        if (!is_aligned16(states[si]) || !is_aligned16(ds)) return false;
        for (int sj = 0; sj < si; ++sj) {
            const int end_i = first[si] + rows[si];
            const int end_j = first[sj] + rows[sj];
            if (!(end_i <= first[sj] || end_j <= first[si])) return false;
            if ((pkeep > 0 || prev.keep[sj] > 0) &&
                (states[si] == states[sj] || ds == a.state[sj])) {
                return false;
            }
        }
        a.state[si] = ds;
        a.first[si] = first[si];
        a.rows[si] = rows[si];
        a.prev_first[si] = pfirst;
        a.prev_keep[si] = pkeep;
    }

    if (any_keep) {
        if (!prev.qkv || !prev.alpha || !prev.beta) return false;
        if (prev.qkv == ro_qkv || prev.alpha == ro_alpha || prev.beta == ro_beta) return false;
        if (!is_aligned16(prev.qkv)) return false;
        a.prev_qkv = static_cast<const float*>(map_metal_dev_ptr_or_self(prev.qkv));
        a.prev_alpha = static_cast<const float*>(map_metal_dev_ptr_or_self(prev.alpha));
        a.prev_beta = static_cast<const float*>(map_metal_dev_ptr_or_self(prev.beta));
        if (!a.prev_qkv || !a.prev_alpha || !a.prev_beta || !is_aligned16(a.prev_qkv)) return false;
        if (a.prev_qkv == a.ro_qkv || a.prev_alpha == a.ro_alpha || a.prev_beta == a.ro_beta) return false;
    }

    if (!gdn_ro_seqs_p8_lazy_ready()) return false;
    g_ro_seqs_p8_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);

    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t out_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t st_b = 4ULL * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t prev_qkv_b = 4ULL * size_t(max_prev_row) * size_t(conv_dim);
    const size_t prev_ab_b = 4ULL * size_t(max_prev_row) * size_t(v_heads);

    constexpr size_t kMaxRes = 7 + Q4GdnRoSeqs::kMaxSeqs;
    const void* r2[kMaxRes]{};
    gpu::metal::Access m2[kMaxRes]{};
    size_t s2[kMaxRes]{};
    size_t nr = 0;
    r2[nr] = ro_qkv;   m2[nr] = gpu::metal::Access::R; s2[nr++] = qkv_b;
    r2[nr] = ro_alpha; m2[nr] = gpu::metal::Access::R; s2[nr++] = ab_b;
    r2[nr] = ro_beta;  m2[nr] = gpu::metal::Access::R; s2[nr++] = ab_b;
    r2[nr] = out;      m2[nr] = gpu::metal::Access::W; s2[nr++] = out_b;
    if (any_keep) {
        r2[nr] = prev.qkv;   m2[nr] = gpu::metal::Access::R; s2[nr++] = prev_qkv_b;
        r2[nr] = prev.alpha; m2[nr] = gpu::metal::Access::R; s2[nr++] = prev_ab_b;
        r2[nr] = prev.beta;  m2[nr] = gpu::metal::Access::R; s2[nr++] = prev_ab_b;
    }
    for (int si = 0; si < n_seqs; ++si) {
        r2[nr] = states[si];
        m2[nr] = (prev.keep[si] > 0) ? gpu::metal::Access::RW : gpu::metal::Access::R;
        s2[nr++] = st_b;
    }

    // CRITICAL: fast_math=false (MTL::MathModeSafe) is mandatory for IEEE-safe FP32 state writes.
    dispatch(kLibNameRoSeqsP8, gdn_ro_seqs_p8_source(), kKernelNameRoSeqsP8Lazy, a, stream,
             {uint32_t(v_heads * 8), uint32_t(n_seqs), 1u}, 128u,
             {r2, nr, true, nullptr, m2, s2},
             /*threadgroup_bytes=*/0u, /*fast_math=*/false);
    return true;
}

uint64_t gdn_ro_seqs_p8_dispatch_count_for_test() noexcept {
    return g_ro_seqs_p8_dispatch_count.load(std::memory_order_relaxed);
}

bool gdn_ro_seqs_to_half_raw(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                             const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                             float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                             const float* o_norm, float* gated_scratch, void* out_xh,
                             int s_dim, int v_heads, int k_heads, int total_rows,
                             float eps, void* stream, const Q4GdnLazyPrev* lazy_prev) {
    if (s_dim != 128 || v_heads <= 0 || k_heads <= 0 || (v_heads % k_heads) != 0 ||
        total_rows < 1 || total_rows > 512) {
        return false;
    }
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_scratch || !out_xh) {
        return false;
    }
    if (static_cast<const void*>(gated_scratch) == out_xh) return false;
    if (!is_aligned16(ro_qkv) || !is_aligned16(gated_scratch) || !is_aligned16(out_xh)) return false;

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnRoSeqsS1Args a1{};
    a1.qkv_gate = qkv_gate;
    a1.beta_alpha = beta_alpha;
    a1.conv_w = conv_w;
    a1.ro_raw_qkv = ro_raw_qkv;
    a1.ro_qkv = ro_qkv;
    a1.ro_alpha = ro_alpha;
    a1.ro_beta = ro_beta;
    a1.dt = dt;
    a1.a_vec = a_vec;
    a1.s_dim = s_dim;
    a1.v_heads = v_heads;
    a1.k_heads = k_heads;
    a1.total_rows = total_rows;
    a1.n_seqs = segs.n;
    a1.conv_dim = conv_dim;
    a1.eps = eps;

    const void* dev_states[Q4GdnRoSeqs::kMaxSeqs]{};
    for (int si = 0; si < segs.n; ++si) {
        const int first = segs.first[si];
        const int srows = segs.rows[si];
        if (first < 0 || srows < 1 || int64_t(first) + int64_t(srows) > int64_t(total_rows) ||
            !segs.past[si] || !segs.state[si]) {
            return false;
        }
        for (int sj = 0; sj < si; ++sj) {
            const int end_i = first + srows;
            const int end_j = segs.first[sj] + segs.rows[sj];
            if (!(end_i <= segs.first[sj] || end_j <= first)) return false;
        }
        void* dp = nullptr;
        void* ds = nullptr;
        if (gpu::host_device_pointer_raw(&dp, const_cast<float*>(segs.past[si])) != gpu::kSuccess || !dp ||
            gpu::host_device_pointer_raw(&ds, const_cast<float*>(segs.state[si])) != gpu::kSuccess || !ds) {
            return false;
        }
        if (!is_aligned16(segs.state[si]) || !is_aligned16(ds)) return false;
        a1.past[si] = dp;
        a1.first[si] = first;
        a1.rows[si] = srows;
        dev_states[si] = ds;
    }

    const bool use_lazy = (lazy_prev != nullptr && lazy_prev->any_prev);
    int lazy_seqs = 0;
    int total_prev_keep = 0;
    if (use_lazy) {
        for (int si = 0; si < segs.n; ++si) {
            if (lazy_prev->first[si] < 0 || lazy_prev->keep[si] < 0) return false;
            if (lazy_prev->keep[si] > 0) {
                ++lazy_seqs;
                total_prev_keep += lazy_prev->keep[si];
                if (int64_t(lazy_prev->first[si]) + int64_t(lazy_prev->keep[si]) > int64_t(INT32_MAX)) return false;
            }
            for (int sj = 0; sj < si; ++sj) {
                if ((lazy_prev->keep[si] > 0 || lazy_prev->keep[sj] > 0) &&
                    (segs.state[si] == segs.state[sj] || dev_states[si] == dev_states[sj])) {
                    return false;
                }
            }
        }
        if (lazy_seqs > 0) {
            if (!lazy_prev->qkv || !lazy_prev->alpha || !lazy_prev->beta) return false;
            if (lazy_prev->qkv == ro_qkv || lazy_prev->qkv == ro_raw_qkv ||
                lazy_prev->alpha == ro_alpha || lazy_prev->beta == ro_beta) {
                return false;
            }
            if (!is_aligned16(lazy_prev->qkv)) return false;
            const void* pq = map_metal_dev_ptr_or_self(lazy_prev->qkv);
            const void* pa = map_metal_dev_ptr_or_self(lazy_prev->alpha);
            const void* pb = map_metal_dev_ptr_or_self(lazy_prev->beta);
            const void* rq = map_metal_dev_ptr_or_self(ro_qkv);
            const void* rraw = map_metal_dev_ptr_or_self(ro_raw_qkv);
            const void* ra = map_metal_dev_ptr_or_self(ro_alpha);
            const void* rb = map_metal_dev_ptr_or_self(ro_beta);
            if (!pq || !pa || !pb || !is_aligned16(pq)) return false;
            if (pq == rq || pq == rraw || pa == ra || pb == rb) return false;
        }
    }

    if (!gdn_ro_seqs_half_ready(stream) || (use_lazy ? !gdn_ro_seqs_p8_lazy_ready() : !gdn_ro_seqs_p8_ready())) {
        return false;
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = 4ULL * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t xh_b = 2ULL * size_t(total_rows) * size_t(d_inner);

    dense_i8_clear_prequant_for_x(out_xh);

    // Stage 1: conv4 + SiLU + Q/K L2 norm + alpha/beta gates (strict fast_math=false).
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GdnOther,
                                      qg_b + ba_b + cw_b + past_b * uint64_t(segs.n) + 2ULL * qkv_b + 2ULL * ab_b,
                                      10ULL * uint64_t(total_rows) * uint64_t(conv_dim));
    }
    {
        const void* r1[9 + Q4GdnRoSeqs::kMaxSeqs]{};
        gpu::metal::Access m1[9 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t s1[9 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t nr = 0;
        r1[nr] = qkv_gate;   m1[nr] = gpu::metal::Access::R; s1[nr++] = qg_b;
        r1[nr] = beta_alpha; m1[nr] = gpu::metal::Access::R; s1[nr++] = ba_b;
        r1[nr] = conv_w;     m1[nr] = gpu::metal::Access::R; s1[nr++] = cw_b;
        r1[nr] = ro_qkv;     m1[nr] = gpu::metal::Access::W; s1[nr++] = qkv_b;
        r1[nr] = ro_raw_qkv; m1[nr] = gpu::metal::Access::W; s1[nr++] = qkv_b;
        r1[nr] = ro_alpha;   m1[nr] = gpu::metal::Access::W; s1[nr++] = ab_b;
        r1[nr] = ro_beta;    m1[nr] = gpu::metal::Access::W; s1[nr++] = ab_b;
        r1[nr] = dt;         m1[nr] = gpu::metal::Access::R; s1[nr++] = vh_b;
        r1[nr] = a_vec;      m1[nr] = gpu::metal::Access::R; s1[nr++] = vh_b;
        for (int si = 0; si < segs.n; ++si) {
            r1[nr] = segs.past[si]; m1[nr] = gpu::metal::Access::R; s1[nr++] = past_b;
        }
        dispatch(kLibNameRoSeqsHalf, gdn_ro_seqs_half_source(), kKernelNameRoSeqsS1, a1, stream,
                 {uint32_t(conv_heads + 1), uint32_t(segs.n), 1u}, 128u,
                 {r1, nr, true, nullptr, m1, s1}, 0u, /*fast_math=*/false);
    }

    // Stage 2: P=8 float4 strict RO state scan (or fused lazy commit + RO scan).
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(
            gpu::metal::ProfCat::GdnScan,
            st_b * (uint64_t(segs.n) + uint64_t(lazy_seqs)) + qkv_b + 2ULL * ab_b + out_b,
            (6ULL * uint64_t(total_rows) + 4ULL * uint64_t(total_prev_keep)) *
                uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim));
    }
    if (use_lazy) {
        if (!gdn_ro_seqs_p8_lazy_dispatch(ro_qkv, ro_alpha, ro_beta, *lazy_prev,
                                          segs.state, a1.first, a1.rows,
                                          gated_scratch, s_dim, v_heads, k_heads, segs.n,
                                          total_rows, stream)) {
            return false;
        }
    } else {
        const void* r2[4 + Q4GdnRoSeqs::kMaxSeqs]{};
        gpu::metal::Access m2[4 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t s2[4 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t nr = 0;
        r2[nr] = ro_qkv;        m2[nr] = gpu::metal::Access::R; s2[nr++] = qkv_b;
        r2[nr] = ro_alpha;      m2[nr] = gpu::metal::Access::R; s2[nr++] = ab_b;
        r2[nr] = ro_beta;       m2[nr] = gpu::metal::Access::R; s2[nr++] = ab_b;
        r2[nr] = gated_scratch; m2[nr] = gpu::metal::Access::W; s2[nr++] = out_b;
        for (int si = 0; si < segs.n; ++si) {
            r2[nr] = segs.state[si]; m2[nr] = gpu::metal::Access::R; s2[nr++] = st_b;
        }
        if (!gdn_ro_seqs_p8_dispatch(ro_qkv, ro_alpha, ro_beta, dev_states, a1.first, a1.rows,
                                     gated_scratch, s_dim, v_heads, k_heads, segs.n, stream,
                                     {r2, nr, true, nullptr, m2, s2})) {
            return false;
        }
    }

    // Stage 3: RMSNorm + o_norm * sigmoid(z) -> clamped FP16 out_xh directly (no FP32 gated_ write-back).
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::NormElem,
                                      qg_b + on_b + out_b + xh_b,
                                      6ULL * uint64_t(total_rows) * uint64_t(d_inner));
    }
    {
        GdnRoSeqsS3Args a3{};
        a3.qkv_gate = qkv_gate;
        a3.o_norm = o_norm;
        a3.gated_in = gated_scratch;
        a3.out_xh = out_xh;
        a3.s_dim = s_dim;
        a3.v_heads = v_heads;
        a3.conv_dim = conv_dim;
        a3.eps = eps;

        const void* r3[4] = {qkv_gate, o_norm, gated_scratch, out_xh};
        const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t s3[4] = {qg_b, on_b, out_b, xh_b};
        dispatch(kLibNameRoSeqsHalf, gdn_ro_seqs_half_source(), kKernelNameRoSeqsS3, a3, stream,
                 {uint32_t(total_rows * v_heads), 1u, 1u}, 128u,
                 {r3, 4u, true, nullptr, m3, s3}, 0u, /*fast_math=*/false);
    }

    g_ro_seqs_to_half_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);
    return true;
}

uint64_t gdn_ro_seqs_to_half_dispatch_count_for_test() noexcept {
    return g_ro_seqs_to_half_dispatch_count.load(std::memory_order_relaxed);
}

uint32_t* gdn_a10_ensure_head_done_for_test(size_t need_count, void* stream) {
    return gdn_a10_scratch().ensure_for(need_count, stream);
}

}  // namespace metal_detail

int metal_gdn_a10_mode() noexcept {
    const int ov = g_override_gdn_a10.load(std::memory_order_relaxed);
    if (ov >= 0) {
        if (ov == 0 || ov == 1 || ov == 2 || ov == 16) return ov;
        return 0;
    }
    static const int env_mode = [] {
        const char* raw = strata::poly::env::env_nonempty_str("STRATA_METAL_GDN_A10");
        if (!raw) return -1;
        return metal_detail::parse_gdn_a10_mode_str(raw);
    }();
    if (env_mode >= 0) return env_mode;
    return metal_detail::metal_tier_defaults_now().gdn_a10_mode;
}

void metal_gdn_a10_set_override(int v) noexcept {
    g_override_gdn_a10.store(v, std::memory_order_relaxed);
}

bool metal_gdn_a10_enabled() noexcept {
    if (metal_gdn_a10_mode() == 0) return false;
    if (!metal_dense_a10_enabled()) return false;
    return gdn_a10_ready();
}

bool metal_gdn_a10_seqs_enabled() noexcept {
    return metal_gdn_a10_enabled() && gdn_a10_seqs_flag_on();
}

void metal_gdn_a10_set_seqs_override(int v) noexcept {
    g_override_gdn_a10_seqs.store(v, std::memory_order_relaxed);
}

bool metal_gdn_commit_v2_enabled() noexcept {
    if (!gdn_commit_v2_flag_on()) return false;
    if (!metal_dense_a10_enabled()) return false;
    return gdn_commit_v2_ready();
}

void metal_gdn_commit_v2_set_override(int v) noexcept {
    g_override_gdn_commit_v2.store(v, std::memory_order_relaxed);
}

bool metal_gdn_a10_pad_head_done_enabled() noexcept {
    return metal_gdn_a10_enabled() && metal_detail::gdn_a10_pad_head_done_flag_on();
}

void metal_gdn_a10_set_pad_head_done_override_for_test(int v) noexcept {
    g_override_gdn_a10_pad_head_done.store(v, std::memory_order_relaxed);
}

bool metal_gdn_a10_tree_adjoint_enabled() noexcept {
    if (!metal_detail::gdn_a10_tree_adjoint_flag_on()) return false;
    if (!metal_gdn_a10_enabled()) return false;
    return gdn_a10_adjoint_ready(false);
}

void metal_gdn_a10_set_tree_adjoint_override(int v) noexcept {
    g_override_gdn_a10_tree_adjoint.store(v, std::memory_order_relaxed);
}

bool metal_gdn_a10_nax_f32_enabled() noexcept {
    if (!metal_detail::gdn_a10_nax_f32_flag_on()) return false;
    if (!metal_gdn_a10_enabled()) return false;
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::metal_force_m3_enabled() ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp ||
        !metal_detail::coop_k4()) {
        return false;
    }
    return gdn_a10_nax_f32_ready();
}

void metal_gdn_a10_nax_f32_set_override(int v) noexcept {
    g_override_gdn_a10_nax_f32.store(v, std::memory_order_relaxed);
}

bool metal_gdn_state_bf16_hw_supported(const metal_detail::MetalHwTopo& topo) noexcept {
    return topo.is_apple10 || topo.gpu_gen >= 15;
}

void metal_gdn_state_bf16_set_override(int v) noexcept {
    g_override_gdn_state_bf16.store(v, std::memory_order_relaxed);
}

bool metal_gdn_state_bf16_enabled() noexcept {
    if (!metal_detail::gdn_state_bf16_flag_on()) return false;
    const auto& topo = metal_detail::hw_topo();
    if (!metal_gdn_state_bf16_hw_supported(topo)) {
        static std::once_flag once_hw;
        std::call_once(once_hw, [&topo] {
            std::fprintf(stderr,
                         "strata-poly: STRATA_METAL_GDN_STATE_BF16=1 requires Apple GPU gen >= 15 (M3/M4/M5+); "
                         "got gpu_gen=%d, falling back to FP32\n",
                         topo.gpu_gen);
        });
        return false;
    }
    if (!gdn_state_bf16_probe_ok()) {
        static std::once_flag once_probe;
        std::call_once(once_probe, [] {
            std::fprintf(stderr,
                         "strata-poly: STRATA_METAL_GDN_STATE_BF16=1 MSL bfloat4 probe failed; "
                         "falling back to FP32\n");
        });
        return false;
    }
    return true;
}

bool metal_gdn_a10_seqs_adjoint_enabled(bool state_bf16) noexcept {
    if (!metal_detail::gdn_a10_seqs_adjoint_flag_on()) return false;
    if (!metal_gdn_a10_enabled()) return false;
    return gdn_a10_adjoint_seqs_ready(state_bf16);
}

void metal_gdn_a10_set_seqs_adjoint_override(int v) noexcept {
    g_override_gdn_a10_seqs_adjoint.store(v, std::memory_order_relaxed);
}

bool metal_gdn_ro_seqs_p8_enabled() noexcept {
    if (!metal_detail::gdn_ro_seqs_p8_flag_on()) return false;
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::hw_topo().is_apple10) return false;
    return gdn_ro_seqs_p8_ready();
}

void metal_gdn_ro_seqs_p8_set_override(int v) noexcept {
    g_override_gdn_ro_seqs_p8.store(v, std::memory_order_relaxed);
}

bool metal_gdn_lazy_commit_enabled() noexcept {
    const int ov = g_override_gdn_lazy_commit.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::metal_autotune_enabled()) return false;
    if (metal_detail::metal_force_m3_enabled()) return false;
    if (ov < 0 && !metal_detail::metal_tier_defaults_now().gdn_lazy_commit) return false;
    return metal_gdn_ro_seqs_p8_enabled();
}

void metal_gdn_lazy_commit_set_override(int v) noexcept {
    g_override_gdn_lazy_commit.store(v, std::memory_order_relaxed);
}

void warm_gdn_a10_pipelines() {
    const bool warm_bf16 = metal_gdn_state_bf16_enabled();
    if (metal_gdn_a10_enabled()) {
        static const bool warmed = [] {
            const auto& src = metal_detail::gdn_a10_source();
            std::string err;
            static constexpr const char* kKernels[] = {
                "poly_a10_gdn_fused_ro_p8",
                "poly_a10_gdn_fused_ro_p16",
                "poly_a10_gdn_state_out_h_ro_p16",
                "poly_a10_gdn_state_out_h_mut_p16",
            };
            for (const char* k : kKernels) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
            }
            return true;
        }();
        (void) warmed;
        if (warm_bf16) {
            static const bool warmed_bf16 = [] {
                const auto& src = metal_detail::gdn_a10_bf16_source();
                std::string err;
                static constexpr const char* kKernelsBf16[] = {
                    "poly_a10_gdn_fused_ro_p8_bf16",
                    "poly_a10_gdn_fused_ro_p16_bf16",
                    "poly_a10_gdn_state_out_h_ro_p16_bf16",
                    "poly_a10_gdn_state_out_h_mut_p16_bf16",
                };
                for (const char* k : kKernelsBf16) {
                    strata::poly::metal_detail::pipeline(kLibNameBf16, src.c_str(), k, err);
                }
                return true;
            }();
            (void) warmed_bf16;
        }
        auto& sc = gdn_a10_scratch();
        if (metal_detail::gdn_a10_pad_head_done_flag_on()) {
            (void) sc.ensure_padded(nullptr);
        } else {
            (void) sc.ensure(nullptr);
        }
        if (metal_gdn_a10_tree_adjoint_enabled()) {
            (void) gdn_a10_adjoint_ready(false);
            if (warm_bf16) (void) gdn_a10_adjoint_ready(true);
            if (metal_gdn_a10_nax_f32_enabled()) {
                (void) gdn_a10_nax_f32_ready();
            }
            warm_gdn_a10_fused_pipelines(false);
            if (warm_bf16) warm_gdn_a10_fused_pipelines(true);
        }
        if (metal_gdn_a10_seqs_adjoint_enabled(false)) {
            (void) sc.ensure(nullptr);
            if (warm_bf16) (void) gdn_a10_adjoint_seqs_ready(true);
            warm_gdn_a10_fused_pipelines(false);
            if (warm_bf16) warm_gdn_a10_fused_pipelines(true);
        }
        if (metal_gdn_a10_seqs_enabled()) {
            (void) sc.ensure(nullptr);
            static const bool warmed_seqs = [] {
                const auto& src = metal_detail::gdn_a10_source();
                std::string err;
                static constexpr const char* kSeqsKernels[] = {
                    "poly_a10_gdn_fused_ro_seqs_p8",
                    "poly_a10_gdn_fused_ro_seqs_p16",
                };
                for (const char* k : kSeqsKernels) {
                    strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
                }
                return true;
            }();
            (void) warmed_seqs;
            if (warm_bf16) {
                static const bool warmed_seqs_bf16 = [] {
                    const auto& src = metal_detail::gdn_a10_bf16_source();
                    std::string err;
                    static constexpr const char* kSeqsKernelsBf16[] = {
                        "poly_a10_gdn_fused_ro_seqs_p8_bf16",
                        "poly_a10_gdn_fused_ro_seqs_p16_bf16",
                    };
                    for (const char* k : kSeqsKernelsBf16) {
                        strata::poly::metal_detail::pipeline(kLibNameBf16, src.c_str(), k, err);
                    }
                    return true;
                }();
                (void) warmed_seqs_bf16;
            }
        }
    }
    if (metal_gdn_commit_v2_enabled()) {
        static const bool warmed_commit_v2 = [] {
            const auto& src = metal_detail::gdn_a10_commit_v2_source();
            std::string err;
            (void) strata::poly::metal_detail::pipeline(kLibNameCommitV2, src.c_str(),
                                        "q4_gdn_commit_all_layers_v2_kernel", err, /*fast_math=*/true);
            return true;
        }();
        (void) warmed_commit_v2;
        if (warm_bf16) (void) gdn_commit_v2_ready(true);
    }
    if (metal_gdn_ro_seqs_p8_enabled()) {
        (void) gdn_ro_seqs_p8_ready();
    }
    if (metal_a10_serial_fuse_qsa_enabled() || metal_a10_serial_fuse_gdn_enabled()) {
        (void) gdn_serial_xh_scratch().ensure(nullptr);
    }
    if (metal_a10_serial_fuse_gdn_enabled()) {
        (void) gdn_ro_seqs_half_ready(nullptr);
    }
    if (metal_gdn_lazy_commit_enabled()) {
        (void) metal_detail::gdn_ro_seqs_p8_lazy_ready();
    }
}

void warm_gdn_a10_seqs_tree_pipelines(bool state_bf16) {
    if (!metal_gdn_a10_enabled()) return;
    (void) gdn_a10_scratch().ensure(nullptr);
    (void) gdn_a10_seqs_tree_ready(state_bf16);
    if (metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) {
        (void) gdn_a10_adjoint_seqs_ready(state_bf16);
        (void) gdn_serial_xh_scratch().ensure(nullptr);
        warm_gdn_a10_fused_pipelines(state_bf16);
    }
}

void* metal_gdn_a10_decode_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const float* past, float* ro_raw_qkv, float* ro_qkv,
                              float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                              const float* state, const float* o_norm, float* gated_io,
                              int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                              bool state_bf16) {
    if (!metal_gdn_a10_enabled()) return nullptr;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows)) return nullptr;
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !state || !o_norm || !gated_io) {
        return nullptr;
    }

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t hd_stride = 1u;
    uint32_t* head_done = gdn_a10_scratch().acquire_solo_head_done(stream, hd_stride);
    if (!head_done) return nullptr;

    if (metal_gdn_a10_tree_adjoint_enabled() && rows <= 16 &&
        metal_detail::gdn_a10_adjoint_tree16_raw(
            qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
            dt, a_vec, state, o_norm, gated_io, out_xh, head_done, /*d_tree=*/nullptr,
            s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
        return out_xh;
    }

    const int mode = metal_gdn_a10_mode();
    if (mode == 2) {
        // Validate all Stage 2 invariants BEFORE dispatching Stage 1 so nullptr has strictly 0 GPU side effects.
        if (hd_stride < 1u || hd_stride > 64u) return nullptr;
        if (state_bf16 && !gdn_a10_ready(true)) return nullptr;
        if ((reinterpret_cast<uintptr_t>(state) & (state_bf16 ? 7ULL : 15ULL)) != 0ULL) return nullptr;
        if (((reinterpret_cast<uintptr_t>(qkv_gate) | reinterpret_cast<uintptr_t>(o_norm) |
              reinterpret_cast<uintptr_t>(gated_io)) & 15ULL) != 0ULL) return nullptr;
        if ((reinterpret_cast<uintptr_t>(out_xh) & 7ULL) != 0ULL) return nullptr;
        metal_detail::q4_gdn_conv_l2_gates_ro_launch(qkv_gate, beta_alpha, conv_w, past,
                                                     ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
                                                     dt, a_vec, s_dim, v_heads, k_heads, rows, eps, stream);
        if (!metal_detail::gdn_a10_state_out_h_raw(/*ro=*/true, qkv_gate, ro_qkv, ro_alpha, ro_beta,
                                                   const_cast<float*>(state), o_norm, gated_io, out_xh, head_done,
                                                   s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
            return nullptr;
        }
        return out_xh;
    }

    const int p_tiles = (mode == 16) ? 16 : 8;
    if (!metal_detail::gdn_a10_fused_ro_raw(p_tiles, qkv_gate, beta_alpha, conv_w, past,
                                            ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec,
                                            state, o_norm, gated_io, out_xh, head_done,
                                            s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_gdn_a10_decode_ro_tree16(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                     const float* past, float* ro_raw_qkv, float* ro_qkv,
                                     float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                     const float* state, const float* o_norm, float* gated_io,
                                     const PolyTreeSpec16* d_tree,
                                     int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                     bool state_bf16) {
    if (!metal_gdn_a10_enabled() || !gdn_a10_tree16_ready(state_bf16)) return nullptr;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows) || rows > 16) return nullptr;
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !state || !o_norm || !gated_io || !d_tree) {
        return nullptr;
    }

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t hd_stride = 1u;
    uint32_t* head_done = gdn_a10_scratch().acquire_solo_head_done(stream, hd_stride);
    if (!head_done) return nullptr;

    if (metal_gdn_a10_tree_adjoint_enabled() && rows <= 16 &&
        metal_detail::gdn_a10_adjoint_tree16_raw(
            qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
            dt, a_vec, state, o_norm, gated_io, out_xh, head_done, d_tree,
            s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
        return out_xh;
    }

    // Validate all Stage 2 invariants BEFORE dispatching Stage 1 so nullptr has strictly 0 GPU side effects.
    if (hd_stride < 1u || hd_stride > 64u) return nullptr;
    if ((reinterpret_cast<uintptr_t>(state) & (state_bf16 ? 7ULL : 15ULL)) != 0ULL) return nullptr;
    if (((reinterpret_cast<uintptr_t>(qkv_gate) | reinterpret_cast<uintptr_t>(o_norm) |
          reinterpret_cast<uintptr_t>(gated_io)) & 15ULL) != 0ULL) return nullptr;
    if ((reinterpret_cast<uintptr_t>(out_xh) & 7ULL) != 0ULL) return nullptr;

    metal_detail::q4_gdn_conv_l2_gates_ro_tree16_launch(qkv_gate, beta_alpha, conv_w, past,
                                                        ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
                                                        dt, a_vec, d_tree, s_dim, v_heads, k_heads, rows, eps, stream);
    if (!metal_detail::gdn_a10_state_out_h_ro_tree16_raw(qkv_gate, ro_qkv, ro_alpha, ro_beta,
                                                         state, o_norm, gated_io, out_xh, head_done, d_tree,
                                                         s_dim, v_heads, k_heads, rows, eps, stream, hd_stride,
                                                         state_bf16)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_gdn_a10_decode_ro_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                   const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                   float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                   const float* o_norm, float* gated_io,
                                   int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                                   bool state_bf16) {
    if (!metal_gdn_a10_seqs_enabled()) return nullptr;
    const int mode = metal_gdn_a10_mode();
    if (mode == 2) return nullptr;  // Mode 2 falls back cleanly to q4_gdn_decode_fused_seqs_ro
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return nullptr;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return nullptr;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return nullptr;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io) {
        return nullptr;
    }

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, total_rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t* head_done = gdn_a10_scratch().ensure_for(size_t(segs.n) * size_t(v_heads), stream);
    if (!head_done) return nullptr;

    const int p_tiles = (mode == 16) ? 16 : 8;
    if (!metal_detail::gdn_a10_fused_ro_seqs_raw(p_tiles, qkv_gate, beta_alpha, conv_w, segs,
                                                 ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec,
                                                 o_norm, gated_io, out_xh, head_done,
                                                 s_dim, v_heads, k_heads, total_rows, eps, stream, state_bf16)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_gdn_a10_decode_ro_seqs_adjoint(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                           const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                           float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                           const float* o_norm, float* gated_io,
                                           const PolyTreeSpec* d_trees, const int* seq_ids,
                                           int s_dim, int v_heads, int k_heads, int total_rows, float eps,
                                           void* stream, bool state_bf16) {
    if (!metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) return nullptr;
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows) || total_rows > 64) return nullptr;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return nullptr;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return nullptr;
    for (int si = 0; si < segs.n; ++si) {
        if (segs.rows[si] < 1 || segs.rows[si] > 8) return nullptr;
    }
    const bool use_p1 = (segs.n * v_heads >= 256) &&
                        metal_detail::metal_autotune_enabled() &&
                        metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo());
    const int p_tiles = use_p1 ? 1 : ((metal_gdn_a10_mode() == 1) ? 8 : 16);
    const bool fused_wants_p1 = metal_detail::gdn_a10_fused_policy_enabled() &&
                                (metal_detail::gdn_a10_fused_seqs_select_p(segs.n, metal_detail::hw_topo()) == 1);
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || (!fused_wants_p1 && p_tiles != 1 && !gated_io)) {
        return nullptr;
    }

    const int d_inner = v_heads * s_dim;
    void* out_xh = nullptr;
    if (total_rows <= 32) {
        out_xh = metal_dense_a10_xh_buf(d_inner, total_rows, /*use_sh_slot=*/false, stream);
    } else {
        if (uint64_t(total_rows) * uint64_t(d_inner) > GdnSerialXhScratch::kMaxElems) return nullptr;
        out_xh = gdn_serial_xh_scratch().ensure(stream);
        if (out_xh && (reinterpret_cast<uintptr_t>(out_xh) & 15ULL) != 0ULL) return nullptr;
    }
    if (!out_xh) return nullptr;
    metal_detail::dense_i8_clear_prequant_for_x(out_xh);

    if (metal_detail::gdn_a10_fused_policy_enabled()) {
        const int fused_p = metal_detail::gdn_a10_fused_seqs_select_p(segs.n, metal_detail::hw_topo());
        uint32_t* fused_hd = (fused_p == 1)
                                 ? nullptr
                                 : gdn_a10_scratch().ensure_for(size_t(segs.n) * size_t(v_heads), stream);
        if ((fused_p == 1 || fused_hd != nullptr) &&
            gdn_a10_fused_seqs_try(state_bf16, qkv_gate, beta_alpha, conv_w, segs,
                                   ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec, o_norm,
                                   gated_io, out_xh, fused_hd, /*head_done_stride=*/1u,
                                   d_trees, /*tree_is_spec16=*/false, seq_ids,
                                   s_dim, v_heads, k_heads, total_rows, eps, stream)) {
            g_adjoint_seqs_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);
            return out_xh;
        }
    }

    if (p_tiles != 1 && !gated_io) return nullptr;
    uint32_t* head_done = (p_tiles == 1) ? nullptr
                                         : gdn_a10_scratch().ensure_for(size_t(segs.n) * size_t(v_heads), stream);
    if (p_tiles != 1 && !head_done) return nullptr;

    if (!metal_detail::gdn_a10_adjoint_seqs_raw(p_tiles, state_bf16, qkv_gate, beta_alpha, conv_w, segs,
                                                ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec,
                                                o_norm, gated_io, out_xh, head_done, d_trees, seq_ids,
                                                s_dim, v_heads, k_heads, total_rows, eps, stream)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_gdn_a10_decode_ro_seqs_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                        const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                        float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                        const float* o_norm, float* gated_io,
                                        const PolyTreeSpec* d_trees, const int* seq_ids,
                                        int s_dim, int v_heads, int k_heads, int total_rows, float eps,
                                        void* stream, int p_tiles, bool state_bf16) {
    if (!metal_gdn_a10_enabled()) return nullptr;
    const int eff_p = (p_tiles == 0) ? 8 : p_tiles;
    if (eff_p != 8 && eff_p != 16 && eff_p != 32) return nullptr;
    if (!gdn_a10_seqs_tree_ready(state_bf16)) return nullptr;
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return nullptr;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return nullptr;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return nullptr;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io || !d_trees) {
        return nullptr;
    }
    if (eff_p == 8 && select_gdn_a10_tree_p8_variant(segs) < 0) return nullptr;

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, total_rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t* head_done = gdn_a10_scratch().ensure_for(size_t(segs.n) * size_t(v_heads), stream);
    if (!head_done) return nullptr;

    if (!metal_detail::gdn_a10_fused_ro_seqs_tree_raw(eff_p, qkv_gate, beta_alpha, conv_w, segs,
                                                      ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec,
                                                      o_norm, gated_io, out_xh, head_done, d_trees, seq_ids,
                                                      s_dim, v_heads, k_heads, total_rows, eps, stream, state_bf16)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_gdn_a10_decode_mutable(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                   float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                                   const float* dt, const float* a_vec, float* state, const float* o_norm,
                                   float* gated_io, int s_dim, int v_heads, int k_heads, int rows,
                                   float eps, void* stream, bool state_bf16) {
    if (!metal_gdn_a10_enabled()) return nullptr;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows)) return nullptr;
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !qkv_tmp || !alpha_tmp || !beta_tmp ||
        !dt || !a_vec || !state || !o_norm || !gated_io) {
        return nullptr;
    }

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t hd_stride = 1u;
    uint32_t* head_done = gdn_a10_scratch().acquire_solo_head_done(stream, hd_stride);
    if (!head_done) return nullptr;

    // Validate all Stage 2 invariants BEFORE dispatching Stage 1 (which mutates S.past in-place)
    // so returning nullptr has strictly 0 GPU side effects.
    if (hd_stride < 1u || hd_stride > 64u) return nullptr;
    if (state_bf16 && !gdn_a10_ready(true)) return nullptr;
    if ((reinterpret_cast<uintptr_t>(state) & (state_bf16 ? 7ULL : 15ULL)) != 0ULL) return nullptr;
    if (((reinterpret_cast<uintptr_t>(qkv_gate) | reinterpret_cast<uintptr_t>(o_norm) |
          reinterpret_cast<uintptr_t>(gated_io)) & 15ULL) != 0ULL) return nullptr;
    if ((reinterpret_cast<uintptr_t>(out_xh) & 7ULL) != 0ULL) return nullptr;

    metal_detail::q4_gdn_conv_l2_gates_launch(qkv_gate, beta_alpha, conv_w, past,
                                              qkv_tmp, alpha_tmp, beta_tmp, dt, a_vec,
                                              s_dim, v_heads, k_heads, rows, eps, stream);
    if (!metal_detail::gdn_a10_state_out_h_raw(/*ro=*/false, qkv_gate, qkv_tmp, alpha_tmp, beta_tmp,
                                               state, o_norm, gated_io, out_xh, head_done,
                                               s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_a10_serial_wo_xh_buf(int cols, int rows, void* stream) {
    if (!(metal_a10_serial_fuse_qsa_for_rows(rows) || metal_a10_serial_fuse_gdn_for_rows(rows))) {
        return nullptr;
    }
    if (cols <= 0 || (cols & 3) != 0 || rows < 1 || rows > 256) return nullptr;
    if (uint64_t(rows) * uint64_t(cols) > GdnSerialXhScratch::kMaxElems) return nullptr;
    if (rows <= 32) {
        if (void* p = metal_dense_a10_xh_buf(cols, rows, /*use_sh_slot=*/false, stream)) {
            if ((reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL) {
                metal_detail::dense_i8_clear_prequant_for_x(p);
                return p;
            }
        }
    }
    void* p = gdn_serial_xh_scratch().ensure(stream);
    if (p) metal_detail::dense_i8_clear_prequant_for_x(p);
    return p;
}

void* metal_gdn_a10_decode_ro_seqs_to_half(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                           const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                           float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                           const float* o_norm, float* gated_scratch,
                                           int s_dim, int v_heads, int k_heads, int total_rows,
                                           float eps, void* stream, bool state_bf16,
                                           const Q4GdnLazyPrev* lazy_prev) {
    if (state_bf16 || s_dim != 128) return nullptr;
    if (!metal_a10_serial_fuse_gdn_for_rows(total_rows)) return nullptr;
    if (!metal_gdn_ro_seqs_p8_enabled()) return nullptr;
    if (v_heads <= 0 || k_heads <= 0 || (v_heads % k_heads) != 0 || total_rows < 1 || total_rows > 256) {
        return nullptr;
    }
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return nullptr;

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_a10_serial_wo_xh_buf(d_inner, total_rows, stream);
    if (!out_xh) return nullptr;
    if (!metal_detail::gdn_ro_seqs_to_half_raw(
            qkv_gate, beta_alpha, conv_w, segs, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
            dt, a_vec, o_norm, gated_scratch, out_xh,
            s_dim, v_heads, k_heads, total_rows, eps, stream, lazy_prev)) {
        return nullptr;
    }
    return out_xh;
}

}  // namespace strata::poly
