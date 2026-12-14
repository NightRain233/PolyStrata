// src/poly/qwen4.cpp - Qwen4 MoE (llama.cpp architecture "qwen4exp") forward pass, QSA indexer, PLE engram, and 4-stream MTP.
// Reference: llama.cpp src/models/qwen4exp.cpp and src/llama-memory-hybrid-idx.cpp.
#include "qwen4.hpp"

#include "draft_vocab.hpp"
#include "fattn.hpp"
#include "gguf_types.hpp"
#include "mmq.hpp"
#include "q35_scratch_arena.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/cold_budget.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "qwen4_ple_mtp.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/poly/metal_repack.hpp"
#endif
#ifdef STRATA_POLY_GDN_MMA
#include "gdn_mma.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::poly {
namespace {

constexpr int kConv = 4;
constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr size_t kScoreFloats = size_t(16) << 20;
constexpr size_t kQ8WorkRows = 2048;

#if defined(STRATA_GPU_METAL)
bool q4_metal_is_apple10() noexcept {
    static const bool on = [] {
        gpu::DeviceProp p{};
        return gpu::get_device_properties(&p, 0) == gpu::kSuccess && std::string_view(p.gcnArchName) == "apple10";
    }();
    return on;
}

bool q4_metal_batch_gdn_wide_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_BATCH_GDN_WIDE");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

bool q4_metal_batch_attn_wide_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_BATCH_ATTN_WIDE");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

bool q4_metal_batch_gr_chunk_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_BATCH_GR_CHUNK");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

bool q4_metal_gr_r16_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_GR_R16");
        return v && std::strcmp(v, "1") == 0 && q4_metal_is_apple10();
    }();
    return on;
}

bool q4_metal_batch_idx_seqs_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_BATCH_IDX_SEQS");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}
#endif

void copy_rows(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t n, cudaMemcpyKind kind,
               const char* what) {
    if (dpitch != width || spitch != width) return ck(cudaMemcpy2D(dst, dpitch, src, spitch, width, n, kind), what);
    ck(cudaMemcpy(dst, src, n * width, kind), what);
}

uint64_t query_host_total_ram_bytes() {
#if defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) return mem;
    return 0;
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (uint64_t) st.ullTotalPhys : 0;
#elif defined(__linux__)
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof(line), f))
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) break;
        std::fclose(f);
        return (uint64_t) kb << 10;
    }
    return 0;
#else
    return 0;
#endif
}

void drop_ple_mmap_pages(const uint8_t* p, size_t n) {
#if defined(__APPLE__)
    const size_t pg = (size_t) std::max<long>(getpagesize(), 4096);
    const uintptr_t a = ((uintptr_t) p + pg - 1) & ~(uintptr_t) (pg - 1);
    const uintptr_t b = ((uintptr_t) p + n) & ~(uintptr_t) (pg - 1);
    if (p && b > a) {
        (void) msync((void*) a, b - a, MS_INVALIDATE);
        (void) madvise((void*) a, b - a, MADV_DONTNEED);
    }
#elif defined(__linux__)
    const size_t pg = (size_t) std::max<long>(sysconf(_SC_PAGESIZE), 4096);
    const uintptr_t a = ((uintptr_t) p + pg - 1) & ~(uintptr_t) (pg - 1);
    const uintptr_t b = ((uintptr_t) p + n) & ~(uintptr_t) (pg - 1);
    if (p && b > a) (void) madvise((void*) a, b - a, MADV_DONTNEED);
#else
    (void) p;
    (void) n;
#endif
}

void advise_ple_mmap_random(const uint8_t* p, size_t n) {
#if defined(__APPLE__)
    const size_t pg = (size_t) std::max<long>(getpagesize(), 4096);
    const uintptr_t a = ((uintptr_t) p + pg - 1) & ~(uintptr_t) (pg - 1);
    const uintptr_t b = ((uintptr_t) p + n) & ~(uintptr_t) (pg - 1);
    if (p && b > a) (void) madvise((void*) a, b - a, MADV_RANDOM);
#elif defined(__linux__)
    const size_t pg = (size_t) std::max<long>(sysconf(_SC_PAGESIZE), 4096);
    const uintptr_t a = ((uintptr_t) p + pg - 1) & ~(uintptr_t) (pg - 1);
    const uintptr_t b = ((uintptr_t) p + n) & ~(uintptr_t) (pg - 1);
    if (p && b > a) (void) madvise((void*) a, b - a, MADV_RANDOM);
#else
    (void) p;
    (void) n;
#endif
}

template <typename T, typename = void>
struct HasBasinEnsureDecodeHeadroom : std::false_type {};
template <typename T>
struct HasBasinEnsureDecodeHeadroom<
    T, std::void_t<decltype(std::declval<T&>().ensure_decode_headroom(
           std::declval<const int*>(), std::declval<int>(), std::declval<int>(), std::declval<void*>()))>>
    : std::true_type {};
static_assert(HasBasinEnsureDecodeHeadroom<BasinKvPool>::value,
              "Contract S2: Qwen4::on_before_direct_bell SFINAE must bind BasinKvPool::ensure_decode_headroom");

template <typename T>
void call_basinkv_ensure_decode_headroom(T& pool, const int* seqs, int n, int tokens_per_seq, void* stream) {
    if constexpr (HasBasinEnsureDecodeHeadroom<T>::value) {
        pool.ensure_decode_headroom(seqs, n, tokens_per_seq, stream);
    } else {
        (void) pool;
        (void) seqs;
        (void) n;
        (void) tokens_per_seq;
        (void) stream;
    }
}

}  // namespace

void Qwen4::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_gdn_ = n_attn_ = n_qsa_ = 0;
    extra_bytes_ = 0;
    ple_extra_off_ = 0;
    out_hc_ = {};
    d_hc_head_ = {};
    mtp_dvocab_ = nullptr;
    mtp_head_rows_ = 0;
    full_snaps_ = false;
    basin_qsa_buf_ = nullptr;
    basin_bscore_blocks_ = 0;
    gr_fused_part_ = nullptr;
    gr_fused_ssg_ = nullptr;
    qsa_cow_snaps_.clear();
}

#if defined(STRATA_GPU_METAL)
bool Qwen4::metal_gpu_ple_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_GPU_PLE");
        return v && v[0] == '1';
    }();
    return on;
}

bool Qwen4::metal_mtp_chain_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_MTP_CHAIN");
        return v && v[0] == '1';
    }();
    return on;
}

int Qwen4::metal_mtp_chain_k() noexcept {
    static const int k = [] {
        const char* v = std::getenv("STRATA_METAL_MTP_CHAIN_K");
        if (v && *v) return std::clamp(std::atoi(v), 1, 7);
        return 3;
    }();
    return k;
}

bool Qwen4::metal_df2_fuse_next_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_DF2_FUSE_NEXT");
        return v && v[0] == '1';
    }();
    return on;
}

void Qwen4::drop_qwen4_metal_graphs() {
    for (auto& kv : mtp_chain_graphs_)
        if (kv.second) cudaGraphExecDestroy((cudaGraphExec_t) kv.second);
    mtp_chain_graphs_.clear();
    for (auto& kv : draft_rows_graphs_)
        if (kv.second) cudaGraphExecDestroy((cudaGraphExec_t) kv.second);
    draft_rows_graphs_.clear();
    mtp_chain_n_ = 0;
    mtp_chain_pos_ = -1;
    mtp_chain_bound_ = -1;
}
#endif

void Qwen4::on_drop_recordings() {
#if defined(STRATA_GPU_METAL)
    drop_qwen4_metal_graphs();
#endif
}

Qwen4::~Qwen4() {
    stop_ple_warmer();
    drain_ple_pending();
    drain_ple_prefetches();
#if defined(STRATA_GPU_METAL)
    if (st_) cudaStreamSynchronize(cs(st_));
    drop_qwen4_metal_graphs();
    d_ple_table_ = nullptr;
#endif
    if (ple_reader_ && ple_reader_->is_open()) {
        const strata::ngram::ReaderStats st = ple_reader_->snapshot();
        if (st.requests > 0) {
            const double hit_pct = 100.0 * (double) st.cache_hits / (double) st.requests;
            const double mib = (double) st.bytes / (1024.0 * 1024.0);
            const double wait_ms = st.wait_us / 1000.0;
            std::fprintf(stderr,
                         "strata-poly: PLE direct reader: %llu rows asked, %llu cache hits (%.1f%%), "
                         "%llu SSD reads (%.2f MiB), %.1f ms collect wait\n",
                         (unsigned long long) st.requests, (unsigned long long) st.cache_hits, hit_pct,
                         (unsigned long long) st.reads, mib, wait_ms);
        }
        ple_reader_->close();
    }
    ple_reader_.reset();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (prev_b6_rows_ >= 0) kernels::native_mmvq_set_b6_rows(prev_b6_rows_);
#endif
    if (ev_df2_tap_) cudaEventDestroy((cudaEvent_t) ev_df2_tap_);
    df2_.reset();
    qsa_cow_snaps_.clear();
    basinkv_.reset();
    if (ple_stream_) cudaStreamSynchronize(cs(ple_stream_));
    if (ev_ple_) cudaEventDestroy((cudaEvent_t) ev_ple_);
    if (ple_stream_) cudaStreamDestroy(cs(ple_stream_));
    if (kv_stream_) cudaStreamSynchronize(cs(kv_stream_));
    for (int i = 0; i < 2; ++i) {
        if (kv_ev_[i]) cudaEventDestroy((cudaEvent_t) kv_ev_[i]);
        if (kv_use_ev_[i]) cudaEventDestroy((cudaEvent_t) kv_use_ev_[i]);
    }
    if (kv_store_ev_) cudaEventDestroy((cudaEvent_t) kv_store_ev_);
    if (kv_stream_) cudaStreamDestroy(cs(kv_stream_));
}

void Qwen4::check_draft_block() {
    if (blocks_[(size_t) n_layer_].gdn)
        throw std::runtime_error("the Qwen4 draft block is not a full-attention/QSA layer; --no-draft loads the model without it");
}

void Qwen4::load_geometry() {
    gdn_mma_.capture_request();
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported qwen4exp model: ") + what);
    };

    hc_ = shape_i("hyper_connection.count");
    hc_lr_ = shape_i("hyper_connection.low_rank");
    need(hc_ >= 1 && hc_ <= 8, "hyper_connection.count must be in [1, 8]");
    need(hc_lr_ > 0, "bad hyper_connection.low_rank");
    hc_dim_ = hc_ * n_embd_;

    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    if (codes_read() && (n_kv_ * head_dim_) % 32 != 0)
        throw std::runtime_error("--kv " + std::string(opt_.kv_format == KvFmt::kQ4_0 ? "q4_0" : "q8_0") +
                                 " needs n_kv*head_dim to be a multiple of 32; got " + std::to_string(n_kv_ * head_dim_));
    const MetaValue* rot = find("rope.dimension_count");
    n_rot_ = rot ? (int) rot->u : head_dim_;
    const MetaValue* ascale = find("attention.scale");
    attn_scale_ = (ascale && ascale->is_num() && ascale->num() > 0.0) ? (float) ascale->num()
                                                                      : (1.f / std::sqrt((float) head_dim_));

    s_dim_ = shape_i("ssm.state_size");
    k_heads_ = shape_i("ssm.group_count");
    v_heads_ = shape_i("ssm.time_step_rank");
    d_inner_ = shape_i("ssm.inner_size");
    conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;

    need(n_kv_ > 0 && n_head_ % n_kv_ == 0 && n_head_ <= 256, "bad attention.head_count");
    need(head_dim_ > 0 && shape_i("attention.value_length") == head_dim_,
         "the attention's keys and values differ in length");
    need(n_rot_ > 0 && n_rot_ % 2 == 0 && n_rot_ <= head_dim_, "bad rope.dimension_count");
    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    need(s_dim_ > 0 && s_dim_ % 32 == 0 && s_dim_ <= 256, "ssm.state_size is not a multiple of 32 up to 256");
    need(k_heads_ > 0 && v_heads_ % k_heads_ == 0 && d_inner_ == v_heads_ * s_dim_, "bad ssm head counts");

    // IMRoPE dimension sections (identical to Qwen3.5)
    if (const MetaValue* sec = find("rope.dimension_sections")) {
        need(sec->type == MetaType::ARRAY && sec->items.size() >= 3, "bad rope.dimension_sections");
        int sections[4] = {}, covered = 0;
        for (size_t i = 0; i < 4 && i < sec->items.size(); ++i) covered += sections[i] = (int) sec->items[i].u;
        need(covered > 0, "empty rope.dimension_sections");
        for (int pair = 0; pair < n_rot_ / 2; ++pair) {
            const int s = pair % covered;
            need(s < 3 * sections[s % 3], "rope.dimension_sections assigns pairs to unused axis");
        }
        sections_ = covered;
    } else {
        sections_ = 1;
    }
    theta_scale_ = std::pow(shape_f("rope.freq_base"), -2.f / (float) n_rot_);

    // Layer recurrence & QSA compression ratios
    const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
    rec_layers_.assign((size_t) n_all, false);
    if (const MetaValue* rec = find("attention.recurrent_layers")) {
        need(rec->type == MetaType::ARRAY && (int) rec->items.size() >= n_layer_, "bad attention.recurrent_layers");
        for (int i = 0; i < n_all; ++i)
            rec_layers_[(size_t) i] = i < (int) rec->items.size() ? (rec->items[(size_t) i].u != 0) : false;
    } else {
        const MetaValue* interval = find("full_attention_interval");
        const int iv = interval && interval->u > 0 ? (int) interval->u : 4;
        for (int i = 0; i < n_layer_; ++i) rec_layers_[(size_t) i] = ((i + 1) % iv) != 0;
    }

    const MetaValue* ih = find("attention.indexer.head_count");
    const MetaValue* id = find("attention.indexer.key_length");
    const MetaValue* itk = find("attention.indexer.top_k");
    idx_heads_ = ih ? (int) ih->u : 0;
    idx_dim_ = id ? (int) id->u : 0;
    idx_top_k_ = itk ? (int) itk->u : 0;

    compress_ratios_.assign((size_t) n_all, 0);
    int max_ratio = 0;
    if (const MetaValue* cr = find("attention.compress_ratios")) {
        need(cr->type == MetaType::ARRAY && (int) cr->items.size() >= n_layer_, "bad attention.compress_ratios");
        for (int i = 0; i < n_all; ++i) {
            const int r = i < (int) cr->items.size() ? (int) cr->items[(size_t) i].u : 0;
            compress_ratios_[(size_t) i] = r;
            if (r > max_ratio) max_ratio = r;
        }
    }
    if (max_ratio > 0) {
        need(idx_heads_ > 0 && idx_dim_ > 0 && idx_dim_ % 32 == 0 && idx_dim_ <= 256, "bad indexer geometry");
        need(idx_top_k_ > 0 && idx_top_k_ % max_ratio == 0, "bad indexer.top_k");
        need(max_ratio < kIdxRawRing, "compress_ratio exceeds indexer ring size");
        qsa_sel_cap_ = idx_top_k_ + max_ratio - 1;
    }

    // Optional PLE (Per-Layer Embedding) n-gram engram
    has_ple_ = false;
    ple_layer_ = -1;
    if (const MetaValue* pl = find("ple.layers"); pl && pl->type == MetaType::ARRAY && !pl->items.empty()) {
        need(pl->items.size() == 1, "only single-layer PLE is supported");
        ple_layer_ = (int) pl->items[0].u;
        need(ple_layer_ >= 0 && ple_layer_ < n_layer_, "bad ple.layers index");
        ple_ngram_ = shape_i("ple.ngram_size");
        ple_per_gram_ = shape_i("ple.heads_per_ngram");
        ple_conv_k_ = shape_i("ple.conv_kernel");
        ple_head_dim_ = shape_i("embedding_length_per_layer_input");
        ple_n_heads_ = (ple_ngram_ - 1) * ple_per_gram_;
        ple_dim_ = ple_n_heads_ * ple_head_dim_;
        ple_dil_ = ple_ngram_;
        ple_hist_len_ = (ple_conv_k_ - 1) * ple_dil_;
        need(ple_ngram_ >= 2 && ple_ngram_ <= 8 && ple_per_gram_ >= 1 && ple_conv_k_ >= 1, "bad ple config");
        need(ple_dim_ == n_embd_, "ple_n_heads * ple_head_dim must equal embedding_length");

        ple_eos_ = shape_i("ple.eos_token_id");
        const MetaValue* img = find("ple.image_token_id");
        ple_img_ = (img && img->u != 0) ? (int32_t) img->u : ple_eos_;

        const MetaValue* mult = find("ple.layer_multipliers");
        const MetaValue* offs = find("ple.head_offsets");
        const MetaValue* vocs = find("ple.head_vocab_sizes");
        need(mult && mult->type == MetaType::ARRAY && (int) mult->items.size() == ple_ngram_,
             "bad ple.layer_multipliers");
        need(offs && offs->type == MetaType::ARRAY && (int) offs->items.size() == ple_n_heads_,
             "bad ple.head_offsets");
        need(vocs && vocs->type == MetaType::ARRAY && (int) vocs->items.size() == ple_n_heads_,
             "bad ple.head_vocab_sizes");
        ple_mult_.resize((size_t) ple_ngram_);
        for (int i = 0; i < ple_ngram_; ++i) ple_mult_[(size_t) i] = mult->items[(size_t) i].u;
        ple_offsets_.resize((size_t) ple_n_heads_);
        ple_vocab_sizes_.resize((size_t) ple_n_heads_);
        for (int i = 0; i < ple_n_heads_; ++i) {
            ple_offsets_[(size_t) i] = offs->items[(size_t) i].u;
            ple_vocab_sizes_[(size_t) i] = vocs->items[(size_t) i].u;
            need(ple_vocab_sizes_[(size_t) i] > 0, "zero ple.head_vocab_sizes entry");
        }

        // Keep the 11+ GB PLE table mmap'd on host; never upload to VRAM.
        const TensorInfo* pt = gg_->find("per_layer_token_embd.weight");
        need(pt != nullptr && pt->shape.size() == 2 && (int) pt->shape[0] == ple_head_dim_,
             "missing or bad per_layer_token_embd.weight");
        ple_type_ = pt->type;
        ple_table_rows_ = pt->shape[1];
        ple_table_ = gg_->data(*pt);
        ple_path_.clear();
        ple_file_offset_ = 0;
        (void) gg_->locate(*pt, ple_path_, ple_file_offset_);
        const size_t payload = gg_->payload(*pt);
        need(ple_table_rows_ > 0 && payload % ple_table_rows_ == 0, "bad per_layer_token_embd payload");
        ple_row_bytes_ = payload / (size_t) ple_table_rows_;
        need(ple_type_ == kTypeF32 || type_converts(ple_type_), "unsupported per_layer_token_embd type");
        if (ple_type_ != kTypeF32 && ple_type_ != kTypeF16 && ple_type_ != kTypeBF16) {
            const int bv = type_block_values(ple_type_);
            need(bv > 0 && ple_head_dim_ % bv == 0, "ple_head_dim not divisible by block size");
        }
        for (int i = 0; i < ple_n_heads_; ++i)
            need(ple_offsets_[(size_t) i] + ple_vocab_sizes_[(size_t) i] <= ple_table_rows_,
                 "ple head offset + vocab_size exceeds per_layer_token_embd rows");
        has_ple_ = true;
    }

    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
    lane_slots_ = true;
    swiglu_q8_ = true;
    dense_type_ = 0;
    dense_requant_head_ = false;
    if (!opt_.dense_requant.empty()) {
        if (!parse_dense_requant(opt_.dense_requant, dense_type_, dense_requant_head_))
            throw std::runtime_error("--dense-requant takes q4_k, q4_0, q5_0, q5_k or iq4_nl (with optional +head "
                                     "suffix), not \"" + opt_.dense_requant + "\"");
        guess_type_ = dense_type_;
    }
    validate_draft_head_options();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // Enable B6=2 (bitwise-exact 2-row-per-block multi-column MMVQ for Q4_K/Q5_K/Q6_K/IQ4_XS) on CUDA unless the user
    // explicitly set STRATA_B6_MMVQ_ROWS; measured +4-5% on Qwen4 DFlash2 with 0 extra VRAM.
    const char* b6_env = std::getenv("STRATA_B6_MMVQ_ROWS");
    if ((!b6_env || !*b6_env) && prev_b6_rows_ < 0) {
        prev_b6_rows_ = kernels::native_mmvq_b6_rows();
        kernels::native_mmvq_set_b6_rows(2);
    }
#endif
}

Dev Qwen4::load_hc_norm(const TensorInfo* t, const std::string& name) {
    if (!t) throw std::runtime_error("the GGUF has no tensor " + name);
    if (t->shape.size() == 2) return upload(t, name, n_embd_, hc_, kF32);
    return upload(t, name, hc_dim_, 1, kF32);
}

Qwen4::GrWeights Qwen4::load_gr(int il, const char* prefix, bool need_inject) {
    auto tname = [&](const char* suf) { return std::string(prefix) + suf; };
    auto get_t = [&](const char* suf) -> const TensorInfo* {
        const std::string s = tname(suf);
        return il >= 0 ? tensor(il, s.c_str()) : gg_->find(s);
    };
    auto full_name = [&](const char* suf) {
        const std::string s = tname(suf);
        return il >= 0 ? blk(il, s.c_str()) : s;
    };
    const Want dense_mat = dense_type_ ? kGuessMat : kAnyMat;
    GrWeights w{};
    w.norm = load_hc_norm(get_t("_norm.weight"), full_name("_norm.weight"));
    if (need_inject && get_t("_down_inject.weight")) {
        w.down_inject = upload(get_t("_down_inject.weight"), full_name("_down_inject.weight"),
                               hc_dim_, hc_lr_ + hc_, dense_mat);
    } else {
        w.down = upload(get_t("_down.weight"), full_name("_down.weight"), hc_dim_, hc_lr_, dense_mat);
        if (need_inject)
            w.inject = upload(get_t("_inject.weight"), full_name("_inject.weight"), hc_dim_, hc_, kAnyMat);
    }
    w.up = upload(get_t("_up.weight"), full_name("_up.weight"), hc_lr_, hc_dim_, dense_mat);
    return w;
}

void Qwen4::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    const Want dense_mat = dense_type_ ? kGuessMat : kAnyMat;
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    auto dmat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, dense_mat); };

    B.hc_attn = load_gr(il, "hc_attn", true);
    B.hc_ffn = load_gr(il, "hc_ffn", true);
    B.gdn = rec_layers_[(size_t) il];
    B.has_ple = has_ple_ && il == ple_layer_;
    B.idx_block = B.gdn ? 0 : compress_ratios_[(size_t) il];

    L.fixed = B.gdn || kv_ring() == 0;

    if (B.has_ple) {
        B.ple_key = mat("ple_key.weight", ple_dim_, hc_dim_);
        B.ple_value = mat("ple_value.weight", ple_dim_, n_embd_);
        B.ple_norm_key = load_hc_norm(tensor(il, "ple_norm_key.weight"), blk(il, "ple_norm_key.weight"));
        B.ple_norm_query = load_hc_norm(tensor(il, "ple_norm_query.weight"), blk(il, "ple_norm_query.weight"));
        B.ple_norm_conv = load_hc_norm(tensor(il, "ple_norm_conv.weight"), blk(il, "ple_norm_conv.weight"));
        B.ple_conv1d = f32("ple_conv1d.weight", ple_conv_k_, hc_dim_);
        ple_extra_off_ = extra_bytes_;
        extra_bytes_ += (size_t) (ple_ngram_ - 1) * sizeof(int32_t);
    }

    if (B.gdn) {
        if (tensor(il, "attn_qkv_gate.weight")) {
            B.wqkv_gate = dmat("attn_qkv_gate.weight", n_embd_, conv_dim_ + d_inner_);
        } else {
            B.wqkv = dmat("attn_qkv.weight", n_embd_, conv_dim_);
            B.wz = dmat("attn_gate.weight", n_embd_, d_inner_);
        }
        if (tensor(il, "ssm_beta_alpha.weight")) {
            B.beta_alpha = mat("ssm_beta_alpha.weight", n_embd_, 2 * v_heads_);
        } else {
            B.alpha = mat("ssm_alpha.weight", n_embd_, v_heads_);
            B.beta = mat("ssm_beta.weight", n_embd_, v_heads_);
        }
        B.conv = f32("ssm_conv1d.weight", kConv, conv_dim_);
        B.dt = f32("ssm_dt.bias", v_heads_);
        B.a = f32("ssm_a", v_heads_);
        B.o_norm = f32("ssm_norm.weight", s_dim_);
        B.wo = dmat("ssm_out.weight", d_inner_, n_embd_);
        ++n_gdn_;
    } else {
        B.wq = dmat("attn_q.weight", n_embd_, (int64_t) 2 * n_head_ * head_dim_);
        B.wk = dmat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = dmat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.q_norm = f32("attn_q_norm.weight", head_dim_);
        B.k_norm = f32("attn_k_norm.weight", head_dim_);
        B.wo = dmat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        // Under --basinkv-qsa, keep the trained QSA indexer resident on trunk attention layers (il < n_layer_) only;
        // exclude the MTP draft block (blk.40) so it does not spend indexer weight/pool VRAM.
        if (B.idx_block > 0 && (!basinkv_on() || (basinkv_qsa_on() && il < n_layer_))) {
            B.idx_q_proj = mat("indexer.q_proj.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
            B.idx_k_proj = mat("indexer.k_proj.weight", n_embd_, idx_dim_);
            B.idx_q_norm = f32("indexer.q_norm.weight", idx_dim_);
            B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_);
            B.extra_off = extra_bytes_;
            extra_bytes_ += (size_t) (B.idx_block - 1) * (size_t) idx_dim_ * sizeof(float);
            ++n_qsa_;
        }
        ++n_attn_;
    }

    load_moe(il);
#if defined(STRATA_GPU_METAL)
    // Metal's q4_shexp_gate_mul reads sh_gate_inp directly as FP32.
    B.sh_gate_inp = f32("ffn_gate_inp_shexp.weight", n_embd_);
#else
    B.sh_gate_inp = upload(tensor(il, "ffn_gate_inp_shexp.weight"), blk(il, "ffn_gate_inp_shexp.weight"),
                           n_embd_, 1, kExactBF16);
#endif

    if (il == n_layer_ - 1) {
        out_hc_ = load_gr(-1, "output_hc", false);
    }
}

void Qwen4::validate_draft_head_options() {
    draft_vocab_file_.clear();
    draft_vocab_ids_.clear();

    const char* env_vf = std::getenv("STRATA_QWEN4_DRAFT_VOCAB_FILE");
    draft_vocab_file_ = !opt_.draft_vocab_file.empty() ? opt_.draft_vocab_file : (env_vf && *env_vf ? env_vf : "");

    const char* env_dv = std::getenv("STRATA_POLY_DF2_VOCAB");
    const bool df2_vocab_env_on = (env_dv && *env_dv);

    if (!draft_vocab_file_.empty() && opt_.draft_vocab >= 0)
        throw std::runtime_error(
            "qwen4: --draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE cannot be combined with --draft-vocab");
    if (!draft_vocab_file_.empty() && df2_vocab_env_on)
        throw std::runtime_error(
            "qwen4: --draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE cannot be combined with STRATA_POLY_DF2_VOCAB");

    if (!draft_vocab_file_.empty()) {
        std::string err;
        if (!load_draft_vocab_file(draft_vocab_file_, n_vocab_, draft_vocab_ids_, err))
            throw std::runtime_error("qwen4: " + err);
    }

#if !defined(STRATA_GPU_METAL)
    if (!draft_vocab_ids_.empty() && (opt_.draft_model.empty() || dg_ != nullptr))
        throw std::runtime_error(
            "qwen4: --draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE with MTP requires Metal on this branch");
#endif
}

void Qwen4::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, dense_type_ ? kGuessMat : kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = load_hc_norm(tensor(n_layer_, "nextn.hnorm.weight"), blk(n_layer_, "nextn.hnorm.weight"));
    d_hc_head_ = load_gr(n_layer_, "nextn.hc_head", false);
#if defined(STRATA_GPU_METAL)
    // Pass 1 only (output_.p is populated after dense_ allocation). Only allocate the zero-copy index table when
    // the embedded or standalone-GGUF MTP block is active (not when --no-draft, --window 1, or DFlash2 is active).
    const bool mtp_active = opt_.draft && opt_.window != 1 && (opt_.draft_model.empty() || dg_ != nullptr);
    if (mtp_active && output_.p && !draft_vocab_ids_.empty()) {
        if (output_.type != kTypeF32 && output_.type != kTypeBF16 &&
            !kernels::native_mmvq_supported((int) output_.type))
            throw std::runtime_error("qwen4: --draft-vocab-file unsupported output.weight GGUF type " +
                                     std::to_string(output_.type));
        const size_t dv_bytes = draft_vocab_ids_.size() * sizeof(int32_t);
        mtp_dvocab_ = (int32_t*) dmalloc(dv_bytes, "MTP curated draft vocab");
        h2d(mtp_dvocab_, draft_vocab_ids_.data(), dv_bytes);
        mtp_head_rows_ = (int) draft_vocab_ids_.size();
        std::fprintf(stderr,
                     "strata-poly: qwen4: MTP curated draft vocab (%d/%d rows, zero-copy indexed, %.2f MiB index; "
                     "target output.weight untouched)\n",
                     mtp_head_rows_, n_vocab_, (double) dv_bytes / 1048576.0);
    }
#endif
}

bool Qwen4::pick_guess(Likeliest* out) {
#if defined(STRATA_GPU_METAL)
    if (mtp_dvocab_) {
        likeliest_remap(logits_, mtp_head_rows_, mtp_dvocab_, out, st_);
        return true;
    }
#else
    (void) out;
#endif
    return false;
}

void Qwen4::load_block_drafter() {
    if (opt_.draft_model.empty() || !opt_.draft || opt_.window <= 1 || dg_) return;
    if (split_ || (opt_.batch > 0 && !hybrid_df2_enabled())) {
        std::fprintf(stderr, "strata-poly: DFlash2 drafter disabled (%s)\n",
                     split_ ? "--layer-split is active" : "--batch > 0 is active");
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "dflash2 load sync");

    DFlash2Drafter::LoadOptions opts;
    opts.target_n_layer = n_layer_;
    opts.target_n_embd = n_embd_;
    opts.target_n_vocab = n_vocab_;
    opts.quant = DFlash2Drafter::WeightQuant::kAuto;
    if (const char* cb = std::getenv("STRATA_POLY_DF2_CB_Q4"); cb && cb[0] == '1') opts.codebook_q4 = true;

    auto d = std::make_unique<DFlash2Drafter>();
    std::string err;
    if (!d->load(opt_.draft_model, device_, err, opts))
        throw std::runtime_error("failed to load DFlash2 drafter (" + opt_.draft_model + "): " + err);

    const uint8_t* te = tok_embd_;
    const uint32_t tt = tok_type_;
    const size_t trow = tok_row_;
    const int ne = n_embd_;
    const int nv = n_vocab_;
    if (!d->bind_host_embed(
            [te, tt, trow, ne, nv](int32_t tok, float* out) {
                if (tok < 0 || tok >= nv) {
                    std::memset(out, 0, (size_t) ne * sizeof(float));
                    return;
                }
                const uint8_t* src = te + (size_t) tok * trow;
                if (tt == kTypeF32) std::memcpy(out, src, (size_t) ne * sizeof(float));
                else type_to_floats(tt, src, out, ne);
            },
            err))
        throw std::runtime_error("failed to bind DFlash2 embeddings: " + err);

    int64_t bind_rows = n_vocab_;
    int64_t active_rows = n_vocab_;
    if (!draft_vocab_ids_.empty()) {
        bind_rows = n_vocab_;
        active_rows = (int64_t) draft_vocab_ids_.size();
    } else if (const char* dv = std::getenv("STRATA_POLY_DF2_VOCAB"); dv && *dv) {
        const int v = std::atoi(dv);
        if (v > 0 && v < n_vocab_) bind_rows = active_rows = v;
    } else if (opt_.draft_vocab > 0 && opt_.draft_vocab < n_vocab_) {
        bind_rows = active_rows = opt_.draft_vocab;
    } else if (opt_.draft_vocab < 0) {
        bind_rows = active_rows = Engine::draft_rows();
    }
    // Without draft_vocab_ids_, slices output_.p in-place (zero extra head VRAM).
    // With draft_vocab_ids_, Metal uses zero-copy indexed-row GEMV (~0.41 MiB index) leaving target output_.p untouched.
    if (!d->bind_head(output_.p, output_.type, bind_rows, draft_vocab_ids_, err, output_.scale))
        throw std::runtime_error("failed to bind DFlash2 LM head: " + err);

    opt_.window = std::min(opt_.window, d->block_size());
    const int max_d = std::max(1, std::min(d->block_size() - 1, opt_.window - 1));
    d->set_max_drafts(max_d);
    if (!d->prepare(d->landing(), err))
        throw std::runtime_error("failed to prepare DFlash2 graphs: " + err);

    df2_early_commit_ = false;
    if (const char* ec = std::getenv("STRATA_POLY_DF2_EARLY_COMMIT"); ec && ec[0] == '1') {
        std::string werr;
        if (d->warm_commit(werr)) {
            df2_early_commit_ = true;
        } else {
            std::fprintf(stderr,
                         "strata-poly: DFlash2 early commit warm failed (%s); falling back to post-window commit\n",
                         werr.c_str());
        }
    }

    df2_tap_slot_.assign((size_t) n_layer_, -1);
    const auto& taps = d->tap_layers();
    for (int s = 0; s < (int) taps.size(); ++s) {
        const int il = taps[(size_t) s];
        if (il >= 0 && il < n_layer_) df2_tap_slot_[(size_t) il] = s;
    }

    const size_t tap_floats = (size_t) d->n_taps() * (size_t) n_embd_;
    h_df2_ring_ = (float*) hmalloc((size_t) kDf2Ring * tap_floats * sizeof(float), "DFlash2 prompt tap ring");
    d_df2_ring_ = nullptr;
#if defined(STRATA_GPU_METAL)
    if (const char* zb = std::getenv("STRATA_METAL_DF2_ZERO_BLIT"); zb && zb[0] == '1') {
        void* dev_ring = nullptr;
        if (cudaHostGetDevicePointer(&dev_ring, h_df2_ring_, 0) == cudaSuccess && dev_ring) {
            d_df2_ring_ = static_cast<float*>(dev_ring);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    d_df2_stage_ = (float*) dmalloc((size_t) kDf2StageRows * tap_floats * sizeof(float), "DFlash2 prompt tap stage");
    d_df2_backup_ =
        (float*) dmalloc((size_t) DFlash2Drafter::kMaxRows * tap_floats * sizeof(float), "DFlash2 landing backup");
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ev_df2_tap");
    ev_df2_tap_ = ev;
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_early_pos0_ = 0;
    df2_early_n_ = 0;
    df2_fused_pos0_ = 0;
    df2_fused_n_ = 0;
    df2_row_off_ = 0;
    df2_in_replay_ = false;
    df2_ring_dirty_ = false;
    df2_owner_seq_ = -1;
    df2_synced_pos_ = -1;
    df2_warm_tokens_ = 0;

    std::fprintf(stderr,
                 "strata-poly: DFlash2 drafter loaded (%s, %d layers, block=%d, taps=%d, head_vocab=%lld/%d%s, "
                 "causal=%d%s%s, %.1f MiB VRAM, capture=%.1f ms)\n",
                 d->weight_quant_name(), d->config().num_layers, d->block_size(), d->n_taps(),
                 (long long) active_rows, n_vocab_, !draft_vocab_ids_.empty() ? " (file)" : "",
                 d->is_causal() ? 1 : 0, df2_early_commit_ ? ", early_commit=1" : "",
                 (opt_.batch > 0 && hybrid_df2_enabled()) ? ", hybrid_batch=1" : "",
                 (double) d->vram_bytes() / 1048576.0, d->ms_capture);
    df2_ = std::move(d);
    if (opt_.window > kSnapPlaces + 1) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t extra = (size_t) (opt_.window - 1 - kSnapPlaces) * recurrent_floats() * sizeof(float);
#if defined(STRATA_GPU_METAL)
            const char* fs_env = std::getenv("STRATA_METAL_FULL_SNAPS");
            const bool allow_fs = fs_env ? (std::strcmp(fs_env, "0") != 0) : (total_b >= (size_t(16) << 30));
            if (allow_fs && free_b > extra + (size_t(1536) << 20)) full_snaps_ = true;
#else
            if (free_b > extra + (size_t(1536) << 20)) full_snaps_ = true;
#endif
        } else {
            (void) cudaGetLastError();
        }
    }
}

size_t Qwen4::recurrent_floats() const {
    size_t n = size_t(n_gdn_) * (size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_);
    if (has_ple_ && runs(ple_layer_)) n += size_t(ple_hist_len_) * (size_t) hc_dim_;
    return n;
}

size_t Qwen4::extra_bytes() const { return extra_bytes_; }

size_t Qwen4::host_extra_bytes() const {
    size_t total = 0;
    if (ple_reader_ && ple_reader_->is_open() && ple_row_bytes_ > 0) {
        const uint64_t cap = ple_reader_->cache_capacity();
        const size_t entry_bytes = ple_row_bytes_ + sizeof(uint32_t);
        if (cap > (uint64_t) (SIZE_MAX / entry_bytes)) return SIZE_MAX;
        total = (size_t) cap * entry_bytes;
    }
    for (const auto& kv : qsa_cow_snaps_) {
        const size_t b = kv.second.bytes;
        total = (total > SIZE_MAX - b) ? SIZE_MAX : (total + b);
    }
    return total;
}

int Qwen4::widest() const { return std::max({hc_dim_, d_inner_, n_head_ * head_dim_, 2 * n_embd_}); }

void Qwen4::alloc_caches() {
    const int ring = kv_ring();
    if (ring > 0 && !axes_)
        std::fprintf(stderr, "strata-poly: Qwen4 KV resident: %d cells in VRAM, %d in pinned RAM\n",
                     ring, opt_.max_context);
    if (opt_.kv_format == KvFmt::kQ8_0 && !axes_) {
        const size_t row_bytes = (size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        std::fprintf(stderr, "strata-poly: Qwen4 q8_0 KV cache: %zu bytes a row\n", row_bytes);
    }
    if (opt_.kv_format == KvFmt::kQ4_0 && !axes_) {
        const size_t q4_row_bytes = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        std::fprintf(stderr, "strata-poly: Qwen4 q4_0 KV cache: %zu bytes a row (%zu K + %zu V)\n", 2 * q4_row_bytes,
                     q4_row_bytes, q4_row_bytes);
    }

    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
    const size_t ple_n = size_t(ple_hist_len_) * (size_t) hc_dim_;
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    const size_t width = (size_t) n_kv_ * head_dim_;
    const size_t codes_row = width;
    const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);

    int8_t* codes = nullptr;
    uint16_t* scales = nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (opt_.kv_format == KvFmt::kQ8_0 && ring == 0) {
        int attn_n = 0;
        for (int il = 0; il < (int) blocks_.size(); ++il) attn_n += runs(il) && !blocks_[(size_t) il].gdn;
        kv_rs_ = size_t(attn_n) * 2 * width;
        if (kv_rs_) {
            codes = (int8_t*) kv_alloc(kv_rs_, 1);
            scales = (uint16_t*) kv_alloc(kv_rs_ / 32 * sizeof(uint16_t), 1);
        }
    }
#endif

    float* st = state_;
    int basin_idx = 0;
    // Layers scored by the model's own QSA indexer never read BasinKV's block summary, so the summary
    // is skipped for a *prefix* of the basin layer range. Track whether that prefix property holds.
    int32_t n_basin_qsa = 0;
    bool    basin_qsa_prefix = true;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.has_ple) {
            B.ple_hist = st;
            st += ple_n;
        }
        if (B.gdn) {
            B.past = st;
            st += past_n;
            B.s = st;
            st += s_n;
        } else if (basinkv_on()) {
            B.basin_layer = basin_idx++;
            // --basinkv-qsa: keep the trunk QSA indexer's raw ring and pooled block keys resident across full context.
            // Excludes the MTP draft block (il == n_layer_), which uses BasinKV's lightweight Quest/Sphere lookahead.
            if (layer_uses_basinkv_qsa(il)) {
                // Both a gap in the layer range and an unusable index block size make the skip unsafe:
                // with `B.idx_block <= 0` the QSA selector no-ops, so Quest/Sphere would have been the only
                // selector left and the summary must stay.
                if (B.basin_layer != n_basin_qsa || B.idx_block <= 0) basin_qsa_prefix = false;
                ++n_basin_qsa;
                B.idx_raw_ring = (float*) seq_alloc((size_t) kIdxRawRing * (size_t) idx_dim_ * sizeof(float),
                                                    "QSA indexer raw ring (BasinKV)");
                const size_t qsa_blocks = (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
                B.idx_pool = (float*) seq_alloc(qsa_blocks * (size_t) idx_dim_ * sizeof(float),
                                                "QSA indexer pool (BasinKV)");
            }
        } else {
            if (codes) {
                B.k_codes = codes;
                B.v_codes = codes + width;
                B.k_scales = scales;
                B.v_scales = scales + width / 32;
                codes += 2 * width;
                scales += 2 * width / 32;
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                if (ring == 0) {
                    B.k_q4 = (block_q4_0*) kv_alloc(q4_row, 1);
                    B.v_q4 = (block_q4_0*) kv_alloc(q4_row, 1);
                }
                B.k_codes = (int8_t*) kv_alloc(codes_row, 1);
                B.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
                B.v_codes = (int8_t*) kv_alloc(codes_row, 1);
                B.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    B.h_k_q4 = (block_q4_0*) hmalloc(full * q4_row, "pinned RAM attention k_q4");
                    B.h_v_q4 = (block_q4_0*) hmalloc(full * q4_row, "pinned RAM attention v_q4");
                }
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                B.k_codes = (int8_t*) kv_alloc(codes_row, 1);
                B.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
                B.v_codes = (int8_t*) kv_alloc(codes_row, 1);
                B.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    B.h_k_codes = (int8_t*) hmalloc(full * codes_row, "pinned RAM attention k_codes");
                    B.h_k_scales = (uint16_t*) hmalloc(full * scales_row, "pinned RAM attention k_scales");
                    B.h_v_codes = (int8_t*) hmalloc(full * codes_row, "pinned RAM attention v_codes");
                    B.h_v_scales = (uint16_t*) hmalloc(full * scales_row, "pinned RAM attention v_scales");
                }
            } else {
                B.keys = (uint16_t*) kv_alloc(row, 1);
                B.vals = (uint16_t*) kv_alloc(row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    B.h_keys = (uint16_t*) hmalloc(full * row, "pinned RAM attention keys");
                    B.h_vals = (uint16_t*) hmalloc(full * row, "pinned RAM attention vals");
                }
            }
            if (B.idx_block > 0) {
                B.idx_raw_ring = (float*) seq_alloc((size_t) kIdxRawRing * (size_t) idx_dim_ * sizeof(float),
                                                    "QSA indexer raw ring");
                if (ring > 0) {
                    // Under --kv-resident, kv_alloc() caps reservations to opt_.kv_resident rows, whereas QSA
                    // pools and scores every block across the full opt_.max_context (512 B per 4-token block).
                    const size_t n_blocks = (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
                    B.idx_pool = (float*) seq_alloc(n_blocks * (size_t) idx_dim_ * sizeof(float),
                                                    "QSA indexer pool (streamed KV)");
                } else {
                    B.idx_pool = (float*) kv_alloc((size_t) idx_dim_ * sizeof(float), B.idx_block);
                }
            }
        }
    }

    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), size_t(1), (size_t) rows_);
    if (axes_) return;

    if (basinkv_on() && basin_idx > 0) {
        BasinKvConfig cfg;
        cfg.n_seqs       = opt_.batch + 1;
        cfg.n_layers     = basin_idx;
        cfg.n_head_q     = n_head_;
        cfg.n_head_kv    = n_kv_;
        cfg.head_dim     = head_dim_;
        cfg.rope_dim     = n_rot_;
        cfg.block_size   = 16;
        basinkv_partition_window(opt_.basinkv_resident, cfg.block_size,
                                 cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
        cfg.max_seq_len  = opt_.max_context;
        cfg.transfer_cap = opt_.basinkv_cap;
        cfg.quest_alpha  = opt_.basinkv_alpha;
        cfg.sphere_beta  = opt_.basinkv_beta;
        cfg.index_mode   = basinkv_parse_index_mode(opt_.basinkv_index);
        cfg.host_quant   = basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        cfg.hot_quant    = basinkv_parse_hot_quant(opt_.basinkv_hot_quant);
        cfg.external_scores = basinkv_qsa_on() && idx_dim_ > 0 && n_qsa_ > 0;
        if (cfg.external_scores) {
            for (int il = 0; il < n_layer_; ++il) {
                if (!runs(il) || !layer_uses_basinkv_qsa(il)) continue;
                const int r = blocks_[(size_t) il].idx_block;
                if (r <= 0 || r > cfg.block_size || (cfg.block_size % r) != 0)
                    throw std::runtime_error("qwen4: --basinkv-qsa requires BasinKV block_size (" +
                                             std::to_string(cfg.block_size) +
                                             ") to be a positive multiple of QSA idx_block (" + std::to_string(r) +
                                             ") at layer " + std::to_string(il));
            }
        }
        // Layers [0, n_basin_qsa) are scored by the model's own indexer and never read the Quest/Sphere
        // block summary; keeping one for them cost ~16 MiB per layer at 256K context for nothing.
        cfg.summary_first_layer = (cfg.external_scores && n_basin_qsa > 0 && basin_qsa_prefix) ? n_basin_qsa : 0;
        cfg.device_id    = device_;
        cfg.pool_mib     = opt_.basinkv_pool_mib;
        basinkv_ = std::make_unique<BasinKvPool>();
        basinkv_->init(cfg);
        const BasinKvFootprint fp = basinkv_->footprint();
        const double mib = 1.0 / double(1024 * 1024);
        if (cfg.is_paged()) {
            std::fprintf(stderr,
                         "strata-poly: Qwen4 BasinKV: %d seqs x %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                         "cap=%d, index=%s (alpha=%.2f, beta=%.2f), host=%s, hot=%s, pool=paged(%d blks), UVA=%s | "
                         "GPU %.1f MiB (hot %.1f + idx %.1f + meta %.1f), pinned RAM %.1f MiB\n",
                         cfg.n_seqs, cfg.n_layers, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                         cfg.block_size, cfg.transfer_cap, basinkv_index_mode_name(cfg.index_mode),
                         cfg.effective_alpha(), cfg.sphere_beta, basinkv_host_quant_name(cfg.host_quant),
                         basinkv_hot_quant_name(cfg.hot_quant),
                         basinkv_->pool_capacity_blocks(),
                         basinkv_->is_using_uva() ? "on" : "off (staged fallback)",
                         fp.gpu_total_bytes * mib, fp.gpu_hot_kv_bytes * mib, fp.gpu_index_bytes * mib,
                         fp.gpu_meta_bytes * mib, fp.host_pinned_bytes * mib);
        } else if (cfg.hot_is_q8()) {
            std::fprintf(stderr,
                         "strata-poly: Qwen4 BasinKV: %d seqs x %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                         "cap=%d, index=%s (alpha=%.2f, beta=%.2f), host=%s, hot=%s, UVA=%s | "
                         "GPU %.1f MiB (hot %.1f + idx %.1f + meta %.1f), pinned RAM %.1f MiB\n",
                         cfg.n_seqs, cfg.n_layers, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                         cfg.block_size, cfg.transfer_cap, basinkv_index_mode_name(cfg.index_mode),
                         cfg.effective_alpha(), cfg.sphere_beta, basinkv_host_quant_name(cfg.host_quant),
                         basinkv_hot_quant_name(cfg.hot_quant),
                         basinkv_->is_using_uva() ? "on" : "off (staged fallback)",
                         fp.gpu_total_bytes * mib, fp.gpu_hot_kv_bytes * mib, fp.gpu_index_bytes * mib,
                         fp.gpu_meta_bytes * mib, fp.host_pinned_bytes * mib);
        } else if (cfg.n_seqs > 1) {
            std::fprintf(stderr,
                         "strata-poly: Qwen4 BasinKV: %d seqs x %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                         "cap=%d, index=%s (alpha=%.2f, beta=%.2f), host=%s, UVA=%s | "
                         "GPU %.1f MiB (hot %.1f + idx %.1f + meta %.1f), pinned RAM %.1f MiB\n",
                         cfg.n_seqs, cfg.n_layers, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                         cfg.block_size, cfg.transfer_cap, basinkv_index_mode_name(cfg.index_mode),
                         cfg.effective_alpha(), cfg.sphere_beta, basinkv_host_quant_name(cfg.host_quant),
                         basinkv_->is_using_uva() ? "on" : "off (staged fallback)",
                         fp.gpu_total_bytes * mib, fp.gpu_hot_kv_bytes * mib, fp.gpu_index_bytes * mib,
                         fp.gpu_meta_bytes * mib, fp.host_pinned_bytes * mib);
        } else {
            std::fprintf(stderr,
                         "strata-poly: Qwen4 BasinKV: %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                         "cap=%d, index=%s (alpha=%.2f, beta=%.2f), host=%s, UVA=%s | "
                         "GPU %.1f MiB (hot %.1f + idx %.1f + meta %.1f), pinned RAM %.1f MiB\n",
                         cfg.n_layers, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                         cfg.block_size, cfg.transfer_cap, basinkv_index_mode_name(cfg.index_mode),
                         cfg.effective_alpha(), cfg.sphere_beta, basinkv_host_quant_name(cfg.host_quant),
                         basinkv_->is_using_uva() ? "on" : "off (staged fallback)",
                         fp.gpu_total_bytes * mib, fp.gpu_hot_kv_bytes * mib, fp.gpu_index_bytes * mib,
                         fp.gpu_meta_bytes * mib, fp.host_pinned_bytes * mib);
        }
        basin_stage_rows_ = std::min(opt_.max_context, std::max(4096, rows_));
        basin_stage_k_ = (uint16_t*) dmalloc((size_t) basin_stage_rows_ * row, "BasinKV prefill stage K");
        basin_stage_v_ = (uint16_t*) dmalloc((size_t) basin_stage_rows_ * row, "BasinKV prefill stage V");

        // --basinkv-qsa: working plane for one QSA score per index block on st_ (per-layer reduced [n_kv, max_blocks]
        // score planes live inside BasinKvPool so background selection across layers never aliases).
        if (cfg.external_scores) {
            const int blk_sz = basinkv_->config().block_size;
            int min_idx_block = 0;
            for (int il = 0; il < n_layer_; ++il) {
                if (!runs(il) || !layer_uses_basinkv_qsa(il)) continue;
                const int r = blocks_[(size_t) il].idx_block;
                if (r > 0 && (min_idx_block == 0 || r < min_idx_block)) min_idx_block = r;
            }
            if (min_idx_block > 0) {
                const int max_qsa_blocks = (opt_.max_context + min_idx_block - 1) / min_idx_block;
                basin_bscore_blocks_ = basinkv_->config().max_blocks();
                basin_qsa_buf_ = (float*) dmalloc((size_t) max_qsa_blocks * sizeof(float), "BasinKV QSA block scores");
                std::fprintf(stderr,
                             "strata-poly: Qwen4 BasinKV-QSA: trunk indexer resident (%d blocks x %d dim, ratio %d, "
                             "summary_first_layer=%d)\n",
                             max_qsa_blocks, idx_dim_,
                             blk_sz / min_idx_block,
                             cfg.summary_first_layer);
            }
        }
    }

    // Ensure score_ holds dense attention scores (non-Metal) and QSA split-K partial / score buffers (<= 16 rows).
#if defined(STRATA_GPU_METAL)
    // Metal dense attention uses online softmax (attend_split_floats() == 0) and never reads score_.
    const size_t dense_sf = 0;
#else
    const size_t dense_sf = (size_t) chunk_ * (size_t) n_head_ * (size_t) opt_.max_context;
#endif
    const size_t qsa_chunks = (qsa_sel_cap_ > 0 && !basinkv_on()) ? (size_t) ((qsa_sel_cap_ + 63) / 64) : 0;
    const size_t qsa_part_sf = qsa_chunks > 0 ? size_t(16) * (size_t) n_head_ * qsa_chunks * (size_t) (head_dim_ + 2) : 0;
#if defined(STRATA_GPU_METAL)
    const size_t qsa_score_min = (qsa_sel_cap_ > 0 && !basinkv_on())
                                     ? std::max<size_t>((size_t) std::max(8, opt_.window), 64) *
                                           (size_t) ((opt_.max_context + 3) / 4)
                                     : 0;
#else
    const size_t qsa_score_min = (qsa_sel_cap_ > 0 && !basinkv_on()) ? (size_t) std::max(8, opt_.window) * (size_t) ((opt_.max_context + 3) / 4) : 0;
#endif
    score_floats_ = std::max({dense_sf, qsa_part_sf, qsa_score_min});
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    score_ = (float*) dmalloc(score_floats_ * sizeof(float), "the attention's scores");
#endif

    if (has_ple_ && runs(ple_layer_)) {
        ple_ring_.assign((size_t) (opt_.batch + 1), {});
        for (auto& rg : ple_ring_) rg.fill(ple_eos_);
        ple_idx_.resize((size_t) rows_ * (size_t) ple_n_heads_);
        h_ple_emb_ = (float*) hmalloc((size_t) rows_ * (size_t) ple_dim_ * sizeof(float), "pinned PLE embeddings");
        cudaStream_t pst = nullptr;
        ck(cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking), "ple_stream");
        ple_stream_ = pst;
        cudaEvent_t pev = nullptr;
        ck(cudaEventCreateWithFlags(&pev, cudaEventDisableTiming), "ev_ple");
        ev_ple_ = pev;

        const uint64_t ple_total_bytes =
            (ple_row_bytes_ > 0 && ple_table_rows_ <= std::numeric_limits<uint64_t>::max() / ple_row_bytes_)
                ? ple_table_rows_ * (uint64_t) ple_row_bytes_
                : std::numeric_limits<uint64_t>::max();
        const uint64_t host_ram = query_host_total_ram_bytes();
        const uint64_t direct_thresh = ple_total_bytes > std::numeric_limits<uint64_t>::max() - (8ULL << 30)
                                           ? std::numeric_limits<uint64_t>::max()
                                           : ple_total_bytes + (8ULL << 30);
        const bool want_direct =
            opt_.ple_direct == 1 || (opt_.ple_direct < 0 && host_ram > 0 && host_ram < direct_thresh);
        if (want_direct) {
            if (ple_path_.empty() || ple_row_bytes_ == 0 || ple_row_bytes_ > strata::ngram::PAGE ||
                ple_table_rows_ > (uint64_t) std::numeric_limits<uint32_t>::max()) {
                std::fprintf(stderr,
                             "strata-poly: PLE direct reader unavailable (path=%s, row_bytes=%zu, rows=%llu); "
                             "falling back to mmap\n",
                             ple_path_.empty() ? "<none>" : ple_path_.c_str(), ple_row_bytes_,
                             (unsigned long long) ple_table_rows_);
            } else {
                auto rd = std::make_unique<strata::ngram::PleReader>();
                std::string err;
                if (rd->open(ple_path_, ple_file_offset_, ple_table_rows_, /*max_inflight=*/256,
                             opt_.ple_cache_rows, err, /*io_thread=*/true, (uint32_t) ple_row_bytes_)) {
                    ple_reader_ = std::move(rd);
                    const size_t max_entries = (size_t) rows_ * (size_t) ple_n_heads_;
                    ple_row_ids_.resize(max_entries);
                    ple_raw_buf_.resize(max_entries * ple_row_bytes_);
                    const size_t miss_cap = (size_t) std::min(rows_, kMaxPlePrefetch) * (size_t) ple_n_heads_;
                    ple_miss_ids_.reserve(miss_cap);
                    ple_miss_raw_.reserve(miss_cap * ple_row_bytes_);
                    for (auto& slot : ple_prefetch_) {
                        slot.active = false;
                        slot.rows.resize((size_t) ple_n_heads_);
                        slot.raw.resize((size_t) ple_n_heads_ * ple_row_bytes_);
                    }
                    ple_prefetch_n_ = 0;
                    ple_draft_n_ = 0;
                    ple_draft_pos_ = -1;
                    ple_draft_bound_ = -1;
                    drop_ple_mmap_pages(ple_table_, (size_t) ple_total_bytes);
                    std::fprintf(stderr,
                                 "strata-poly: PLE direct reader: %s (%.2f GiB, %zu B/row, cache=%llu rows / %.1f MiB, %s)\n",
                                 ple_path_.c_str(), (double) ple_total_bytes / (double) (1ULL << 30), ple_row_bytes_,
                                 (unsigned long long) ple_reader_->cache_capacity(),
                                 (double) (ple_reader_->cache_capacity() * (ple_row_bytes_ + sizeof(uint32_t))) / 1048576.0,
                                 opt_.ple_direct == 1 ? "forced" : "auto");
                } else {
                    std::fprintf(stderr, "strata-poly: PLE direct reader failed (%s); falling back to mmap\n",
                                 err.c_str());
                }
            }
        }
        if (!ple_reader_) {
            if (host_ram > 0 && host_ram < direct_thresh) {
                advise_ple_mmap_random(ple_table_, (size_t) ple_total_bytes);
            }
        }
#if defined(STRATA_GPU_METAL)
        if (!ple_reader_ && metal_gpu_ple_enabled() && ple_ngram_ > 0 && ple_n_heads_ > 0) {
            d_ple_mult_ = (uint64_t*) dmalloc(ple_mult_.size() * sizeof(uint64_t), "PLE mult");
            d_ple_offsets_ = (uint64_t*) dmalloc(ple_offsets_.size() * sizeof(uint64_t), "PLE offsets");
            d_ple_vocab_sizes_ = (uint64_t*) dmalloc(ple_vocab_sizes_.size() * sizeof(uint64_t), "PLE vocab sizes");
            h2d(d_ple_mult_, ple_mult_.data(), ple_mult_.size() * sizeof(uint64_t));
            h2d(d_ple_offsets_, ple_offsets_.data(), ple_offsets_.size() * sizeof(uint64_t));
            h2d(d_ple_vocab_sizes_, ple_vocab_sizes_.data(), ple_vocab_sizes_.size() * sizeof(uint64_t));
            d_ple_ctx_ = (int32_t*) dmalloc((size_t) rows_ * (size_t) ple_ngram_ * sizeof(int32_t), "PLE context ids");
            h_ple_ctx_ = (int32_t*) hmalloc((size_t) rows_ * (size_t) ple_ngram_ * sizeof(int32_t),
                                            "pinned PLE context ids");
        }
#endif
    }

    if (ring > 0) {
        const size_t srows = (size_t) std::max(kv_stage_rows(), qsa_sel_cap_ + 64);
        q4_stage_srows_ = std::max((int) srows, opt_.prompt_batch > 0 ? opt_.prompt_batch : 2048);
        if (opt_.kv_format == KvFmt::kQ4_0) {
            q4_stage_k_ = (block_q4_0*) dmalloc((size_t) q4_stage_srows_ * q4_row, "KV Q4 write stage K");
            q4_stage_v_ = (block_q4_0*) dmalloc((size_t) q4_stage_srows_ * q4_row, "KV Q4 write stage V");
        }
        for (int b = 0; b < 2; ++b) {
            KvStage& S = kv_stage_[b];
            if (opt_.kv_format == KvFmt::kQ4_0) {
                S.k_q4 = (block_q4_0*) dmalloc(srows * q4_row, "KV ping-pong k_q4");
                S.v_q4 = (block_q4_0*) dmalloc(srows * q4_row, "KV ping-pong v_q4");
                S.k_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong k_codes");
                S.k_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong k_scales");
                S.v_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong v_codes");
                S.v_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong v_scales");
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                S.k_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong k_codes");
                S.k_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong k_scales");
                S.v_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong v_codes");
                S.v_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong v_scales");
            } else {
                S.keys = (uint16_t*) dmalloc(srows * row, "KV ping-pong keys");
                S.vals = (uint16_t*) dmalloc(srows * row, "KV ping-pong vals");
            }
        }
        cudaStream_t kst = nullptr;
        ck(cudaStreamCreateWithFlags(&kst, cudaStreamNonBlocking), "kv_stream");
        kv_stream_ = kst;
        for (int b = 0; b < 2; ++b) {
            cudaEvent_t ev = nullptr, uev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "kv_ev");
            ck(cudaEventCreateWithFlags(&uev, cudaEventDisableTiming), "kv_use_ev");
            kv_ev_[b] = ev;
            kv_use_ev_[b] = uev;
        }
        cudaEvent_t sev = nullptr;
        ck(cudaEventCreateWithFlags(&sev, cudaEventDisableTiming), "kv_store_ev");
        kv_store_ev_ = sev;
        const int limit = draft_ ? n_layer_ + 1 : n_layer_;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            if (!runs(il)) continue;
            int next = -1;
            for (int j = il + 1; j < limit; ++j) {
                if (runs(j) && !blocks_[(size_t) j].gdn) {
                    next = j;
                    break;
                }
            }
            blocks_[(size_t) il].next_attn = next;
        }
        if (qsa_sel_cap_ > 0) {
            h_sel_ids_ = (int32_t*) hmalloc((size_t) rows_ * (size_t) qsa_sel_cap_ * sizeof(int32_t), "QSA host sel_ids");
            h_sel_count_ = (int32_t*) hmalloc((size_t) rows_ * sizeof(int32_t), "QSA host sel_count");
            if (opt_.kv_format == KvFmt::kQ4_0) {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * q4_row, "QSA gather k_q4");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * q4_row, "QSA gather v_q4");
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * codes_row, "QSA gather k_codes");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * codes_row, "QSA gather v_codes");
                h_qsa_ks_ = hmalloc((size_t) qsa_sel_cap_ * scales_row, "QSA gather k_scales");
                h_qsa_vs_ = hmalloc((size_t) qsa_sel_cap_ * scales_row, "QSA gather v_scales");
            } else {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * row, "QSA gather keys");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * row, "QSA gather vals");
            }
        }
    }

    axes_ = (int32_t*) dmalloc((size_t) rows_ * 3 * sizeof(int32_t), "a call's rotary positions");
    blk_axes_ = (int32_t*) dmalloc((size_t) rows_ * 3 * sizeof(int32_t), "a call's indexer block rotary positions");
    h_axes_.resize((size_t) rows_ * 3);
    h_blk_axes_.resize((size_t) rows_ * 3);
    const size_t cnt_bytes =
        (size_t) std::max({16, (hc_lr_ + 31) / 32, (n_embd_ + 31) / 32}) * sizeof(unsigned);
    gr_q8_cnt_ = (unsigned*) dmalloc(cnt_bytes, "GR Q8_1 counters");
    zero_vram(gr_q8_cnt_, cnt_bytes);
    if (hc_lr_ % 32 == 0)
        gr_lo_q8_ = dmalloc(8 * kernels::native_q8_1_bytes(hc_lr_), "GR lo Q8_1 scratch");
#if defined(STRATA_GPU_METAL)
    if (draft_ && metal_mtp_chain_enabled()) {
        d_mtp_tok_ = (int32_t*) dmalloc(16 * sizeof(int32_t), "MTP chain tokens");
        d_mtp_block_ = (Likeliest*) dmalloc(8 * sizeof(Likeliest), "MTP chain picks");
        d_mtp_at_ = (long long*) dmalloc(16 * sizeof(long long), "MTP chain positions");
    }
    if (opt_.metal_optimize && q4_metal_gr_fused_enabled()) {
        const auto sc = q4_gr_fused_scratch_size(n_embd_, hc_, hc_lr_, 8);
        if (sc.part_floats > 0 && sc.ssg_floats > 0) {
            gr_fused_part_ = (float*) dmalloc(sc.part_floats * sizeof(float), "GR fused part");
            gr_fused_ssg_ = (float*) dmalloc(sc.ssg_floats * sizeof(float), "GR fused ssg");
        }
    }
    if (opt_.metal_optimize && (q4_metal_parallel_waves_enabled() || q4_metal_fused_epilogue_enabled())) {
        if ((n_ff_shexp_ % 32) == 0) {
            sh_q8_ = dmalloc(8 * kernels::native_q8_1_bytes(n_ff_shexp_), "ShExp Q8_1 scratch");
        }
        sh_fo_ = (float*) dmalloc(8 * (size_t) n_embd_ * sizeof(float), "ShExp output scratch");
        if (!layers_.empty()) {
            const size_t nl = layers_.size();
            d_sh_tables_ = (const void**) dmalloc(nl * sizeof(void*), "ShExp indirect tables");
            d_sh_zero_ids_ = (int32_t*) dmalloc(8 * sizeof(int32_t), "ShExp zero ids");
            std::vector<const void*> h_sh(nl, nullptr);
            for (size_t il = 0; il < nl; ++il) h_sh[il] = layers_[il].sh_gate.p;
            const int32_t zeros[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            h2d(d_sh_tables_, h_sh.data(), nl * sizeof(void*));
            h2d(d_sh_zero_ids_, zeros, sizeof(zeros));
            ck(gpu::metal::register_indirect(d_sh_tables_, h_sh.data(), nl), "ShExp indirect register");
        }
    }
    all_layers_moe_combine_ok_ = true;
    for (int il = lo_; il < hi_ && all_layers_moe_combine_ok_; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        const Block& B = blocks_[(size_t) il];
        const bool gate_ok = L.gate_inp.p && (L.gate_inp.type == kTypeF32 || L.gate_inp.type == kTypeBF16) &&
                             L.gate_inp.scale == 1.0f;
        const bool sh_gate_ok = B.sh_gate_inp.p && B.sh_gate_inp.type == kTypeF32 && B.sh_gate_inp.scale == 1.0f;
        const bool clamp_ok = (!std::isfinite(clamp_exp_[(size_t) il]) || clamp_exp_[(size_t) il] <= 0.f) &&
                              (!std::isfinite(clamp_shexp_[(size_t) il]) || clamp_shexp_[(size_t) il] <= 0.f);
        if (L.mixed() || !L.h_s_down.empty() || !gate_ok || !sh_gate_ok || !clamp_ok) {
            all_layers_moe_combine_ok_ = false;
        }
    }
#endif
}

void Qwen4::assign_scratch() {
    const size_t n = (size_t) buf_rows_;
    const size_t heads = n * (size_t) n_head_ * (size_t) head_dim_;
    const size_t kv = n * (size_t) n_kv_ * (size_t) head_dim_;

    // GR buffers (kept outside recurrent/attention union; gr_xn_ >= 2*hc_dim_ for MTP eh_concat even at buf_rows_==1)
    gr_xn_ = fbuf(std::max<size_t>(n, 2) * (size_t) hc_dim_);
    gr_gate_ = fbuf(n * (size_t) hc_dim_);
    gr_lo_inj_ = fbuf(n * (size_t) (hc_lr_ + hc_));
    gr_lo_ = fbuf(n * (size_t) hc_lr_);
    gr_inj_attn_ = fbuf(n * (size_t) hc_);
    gr_inj_ffn_ = fbuf(n * (size_t) hc_);

    // PLE prefetched embeddings stay live from begin_step() through blk.1
    if (has_ple_ && runs(ple_layer_)) {
        ple_emb_ = fbuf(n * (size_t) ple_dim_);
    }

    // Disjoint phases: GDN vs Attention+QSA vs PLE temporaries
    const std::array<size_t, 8> recurrent = {
        n * (size_t) (conv_dim_ + d_inner_),   // qkv_gate_
        n * (size_t) conv_dim_,                // proj_
        n * (size_t) conv_dim_,                // qkv_
        n * (size_t) d_inner_,                 // z_
        n * (size_t) (2 * v_heads_),           // beta_alpha_
        n * (size_t) v_heads_,                 // alpha_
        n * (size_t) v_heads_,                 // beta_
        n * (size_t) d_inner_                  // gated_
    };
    const bool need_idx_proj = idx_dim_ > 0 && (!basinkv_on() || (basinkv_qsa_on() && n_qsa_ > 0));
    const size_t idx_q_sz = need_idx_proj ? n * (size_t) idx_heads_ * (size_t) idx_dim_ : 0;
    const size_t idx_k_sz = need_idx_proj ? n * (size_t) idx_dim_ : 0;
    const size_t sel_sz = (qsa_sel_cap_ > 0 && !basinkv_on()) ? n * (size_t) qsa_sel_cap_ : 0;
    const std::array<size_t, 12> attention = {
        2 * heads,                                                                  // qg_
        heads,                                                                      // q_
        kv,                                                                         // kraw_
        kv,                                                                         // k_
        kv,                                                                         // v_
        heads,                                                                      // att_
        buf_rows_ >= kStageRows ? heads + heads / 2 + 1 + 3 * n * n_head_ : 0,      // awork_
        idx_q_sz,                                                                   // idx_qraw_
        idx_q_sz,                                                                   // idx_q_
        idx_k_sz,                                                                   // idx_kraw_
        sel_sz,                                                                     // qsa_sel_ids_
        (qsa_sel_cap_ > 0 && !basinkv_on()) ? n : 0                                 // qsa_sel_count_
    };
    const auto layout = poly_scratch::plan(recurrent, attention);
    const size_t ple_tmp_need = (has_ple_ && runs(ple_layer_))
                                    ? (n * (size_t) hc_dim_ + n * (size_t) n_embd_ + 2 * n * (size_t) hc_dim_)
                                    : 0;
    float* arena = fbuf(std::max(layout.total, ple_tmp_need));
    auto at = [&](size_t off) { return arena != nullptr ? arena + off : nullptr; };

    qkv_gate_ = at(layout.a[0]);
    proj_ = at(layout.a[1]);
    qkv_ = at(layout.a[2]);
    z_ = at(layout.a[3]);
    beta_alpha_ = at(layout.a[4]);
    alpha_ = at(layout.a[5]);
    beta_ = at(layout.a[6]);
    gated_ = at(layout.a[7]);

    qg_ = at(layout.b[0]);
    q_ = at(layout.b[1]);
    kraw_ = at(layout.b[2]);
    k_ = at(layout.b[3]);
    v_ = at(layout.b[4]);
    att_ = at(layout.b[5]);
    if (buf_rows_ >= kStageRows) awork_ = at(layout.b[6]);
    idx_qraw_ = at(layout.b[7]);
    idx_q_ = at(layout.b[8]);
    idx_kraw_ = at(layout.b[9]);
    qsa_sel_ids_ = (int32_t*) at(layout.b[10]);
    qsa_sel_count_ = (int32_t*) at(layout.b[11]);

    if (has_ple_ && runs(ple_layer_)) {
        ple_k_ = at(0);
        ple_v_ = at(n * (size_t) hc_dim_);
        ple_gated_ = at(n * (size_t) hc_dim_ + n * (size_t) n_embd_);
        ple_conv_in_ = at(2 * n * (size_t) hc_dim_ + n * (size_t) n_embd_);
    }

#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
    score_ = score_floats_ > 0 ? fbuf(score_floats_) : nullptr;
#endif
#if !defined(STRATA_GPU_METAL)
    const bool basinkv_q8_hot = basinkv_on() && basinkv_parse_hot_quant(opt_.basinkv_hot_quant) == BasinHotQuant::kQ8_0;
#else
    const bool basinkv_q8_hot = false;  // Metal attend_batch reads Kvq8 natively without q8w_
#endif
    if (buf_rows_ >= kStageRows && (codes_read() || basinkv_q8_hot)) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * (size_t) head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
    if (kv_ring() > 0 || basinkv_on()) {
        part_out_ = fbuf(heads);
        part_ml_ = fbuf(4 * n * (size_t) n_head_);
    }

    if (gdn_mma_.initialize([&] {
#ifdef STRATA_POLY_GDN_MMA
            return gdn_mma_available(s_dim_, v_heads_, k_heads_);
#else
            return false;
#endif
        })) {
        std::fprintf(stderr, "strata-poly: Qwen4 STRATA_GDN_MMA: %s\n",
                     gdn_mma_.enabled() ? "prefill through chunked GDN MMA (sigmoid gate)"
                                        : "unchanged (unsupported shape, architecture or shared memory)");
    }

    const char* fa = std::getenv("STRATA_FATTN");
    if (buf_rows_ >= kStageRows && !(fa && std::atoi(fa) == 0) && !fattn_) {
        fattn_ = fattn_fits(head_dim_, n_head_, n_kv_, buf_rows_, score_floats_);
    }
    const char* fd = std::getenv("STRATA_FDEC");
    if (!(fd && std::atoi(fd) == 0) && !fdec_) {
        fdec_ = fdec_fits(head_dim_, n_head_, n_kv_, (int) opt_.max_context, score_floats_);
        fdec_from_ = fd && std::atoi(fd) == 1 ? 0 : 4096;
    }
    sg_ = fbuf(n);
}

void Qwen4::reset_call() {
    drain_ple_pending();
    release_read_ple_buffers();
    ple_prepared_rows_ = 0;
    read_next_ple_ = {};
    ple_wait_needed_ = false;
    gr_deferred_write_ = false;
    gr_deferred_moe_combine_ = false;
    gr_xq_stale_ = false;
    gr_attn_xh_ = nullptr;
    agg_ffn_xh_dst_ = nullptr;
    agg_ffn_xh_written_ = false;
    sh_gu_mode_ = 0;
    df2_row_off_ = 0;
}

void Qwen4::on_copy_seq(int from, int to) {
#if defined(STRATA_GPU_METAL)
    if (to == mtp_chain_bound_) {
        mtp_chain_n_ = 0;
        mtp_chain_pos_ = -1;
        mtp_chain_bound_ = -1;
    }
#endif
    if (has_ple_ && runs(ple_layer_) && (size_t) from < ple_ring_.size() && (size_t) to < ple_ring_.size()) {
        ple_ring_[(size_t) to] = ple_ring_[(size_t) from];
    }
    if (df2_) {
        if (hybrid_df2_enabled() && from == df2_owner_seq_ && from == 0 && to > 0 && df2_synced_pos_ == pos_) {
            if (df2_pending_n_ > 0) flush_df2_pending();
            std::string err;
            (void) df2_->early_commit_sync(err);
            df2_early_n_ = 0;
            df2_fused_n_ = 0;
            df2_owner_seq_ = to;
        } else if (!hybrid_df2_enabled() || to == df2_owner_seq_) {
            if (df2_early_n_ > 0) {
                std::string err;
                (void) df2_->early_commit_sync(err);
            }
            df2_pending_pos0_ = 0;
            df2_pending_n_ = 0;
            df2_early_pos0_ = 0;
            df2_early_n_ = 0;
            df2_fused_pos0_ = 0;
            df2_fused_n_ = 0;
            df2_synced_pos_ = -1;
            df2_warm_tokens_ = 0;
        }
    }
    if (basinkv_) basinkv_->copy_seq(from, to, st_);
}

void Qwen4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    if (gr_inj_ffn_) gr_inj_ffn_ += by * (ptrdiff_t) hc_;
    if (ple_emb_) ple_emb_ += by * (ptrdiff_t) ple_dim_;
#if defined(STRATA_GPU_METAL)
    if (d_ple_ctx_) d_ple_ctx_ += by * (ptrdiff_t) ple_ngram_;
#endif
    if (sg_) sg_ += by;
    df2_row_off_ += (int) by;
}

void Qwen4::begin_step(const int32_t* tokens, int n) {
    if (df2_) {
        if (df2_pending_n_ > 0 && !df2_in_replay_) flush_df2_pending();
        df2_->wait_early_commit(st_);
        if (!df2_in_replay_) df2_early_n_ = 0;
    }
    if (!has_ple_ || !runs(ple_layer_)) return;
    const int stage_min = moe_stage_min_rows();
    const bool async_ple = (n >= stage_min) && !rows_of_;
    prepare_ple(tokens, n, async_ple, n < stage_min, /*upload_gpu=*/true);
    ple_prepared_rows_ = n;
}

bool Qwen4::prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                   int* extra_words) {
    if (df2_) {
        if (df2_pending_n_ > 0 && !df2_in_replay_) flush_df2_pending();
        df2_->wait_early_commit(st_);
        if (!df2_in_replay_) df2_early_n_ = 0;
    }
    if (!has_ple_ || !runs(ple_layer_)) {
        if (h_extra) *h_extra = nullptr;
        if (d_extra) *d_extra = nullptr;
        if (extra_words) *extra_words = 0;
        return true;
    }
    if (ple_reader_ && ple_reader_->is_open()) return false;
#if defined(STRATA_GPU_METAL)
    // Caller (try_eval_full_graph / try_window_full_graph) has already synchronized st_.
    prepare_ple(tokens, n, /*async_stream=*/false, /*direct_metal=*/true, /*upload_gpu=*/false);
    ple_prepared_rows_ = n;
    if (d_ple_table_ || gpu::host_view(ple_emb_) != nullptr) {
        if (h_extra) *h_extra = nullptr;
        if (d_extra) *d_extra = nullptr;
        if (extra_words) *extra_words = 0;
    } else {
        if (h_extra) *h_extra = h_ple_emb_;
        if (d_extra) *d_extra = ple_emb_;
        if (extra_words) *extra_words = n * ple_dim_;
    }
    return true;
#else
    prepare_ple(tokens, n, /*async_stream=*/false, /*direct_metal=*/false, /*upload_gpu=*/false);
    ple_prepared_rows_ = n;
    if (h_extra) *h_extra = h_ple_emb_;
    if (d_extra) *d_extra = ple_emb_;
    if (extra_words) *extra_words = n * ple_dim_;
    return true;
#endif
}

void Qwen4::prepare_read_ple(int il, const int32_t* tokens, int64_t pos, int n) {
    if (!has_ple_ || !runs(ple_layer_) || il != ple_layer_ - 1) return;
    if (!ple_reader_ || !ple_reader_->is_open() || !tokens || n <= 0 || rows_of_) return;
    drain_ple_pending();
    drain_ple_prefetches();
    const int m = std::min(n, kMaxReadPleTokens);
    const size_t H = (size_t) ple_n_heads_;
    const size_t rb = ple_row_bytes_;
    const size_t count = (size_t) m * H;

    // Hash all `m` tokens of the upcoming layer-major read using a read-only snapshot of ple_ring_[bound_].
    // We intentionally do NOT mutate ple_ring_[bound_] here: Qwen4::ple() advances ple_ring_[bound_] pack-by-pack
    // as each pack executes at ple_layer_, keeping checkpoint marks and mid-read cancellation 100% exact.
    read_ple_.tokens.resize((size_t) m);
    for (int t = 0; t < m; ++t) read_ple_.tokens[(size_t) t] = image_at(pos + t) ? ple_img_ : tokens[t];
    const auto rg_init = ple_ring_[(size_t) bound_];
    read_ple_.row_ids.resize(count);
    read_ple_.raw.resize(count * rb);

    for (int t = 0; t < m; ++t) {
        const int64_t p = pos + t;
        int64_t ctx[8];
        ctx[0] = (int64_t) read_ple_.tokens[(size_t) t];
        bool cut = false;
        for (int s = 1; s < ple_ngram_; ++s) {
            const int64_t pp = p - s;
            int32_t pt = -1;
            if (!cut && pp >= 0) {
                pt = (pp >= pos) ? read_ple_.tokens[(size_t) (pp - pos)] : rg_init[(size_t) (pp & (kPleRing - 1))];
            }
            cut = cut || pt < 0 || pt == ple_eos_;
            ctx[s] = cut ? (int64_t) ple_eos_ : (int64_t) pt;
        }
        uint32_t* dst = read_ple_.row_ids.data() + (size_t) t * H;
        for (int ng = 2; ng <= ple_ngram_; ++ng) {
            uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
            for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
            const int base = (ng - 2) * ple_per_gram_;
            for (int g = 0; g < ple_per_gram_; ++g) {
                const int h = base + g;
                const uint64_t r = mixed % ple_vocab_sizes_[(size_t) h] + ple_offsets_[(size_t) h];
                dst[h] = r < ple_table_rows_ ? (uint32_t) r : UINT32_MAX;
            }
        }
    }

    read_ple_.ticket = ple_reader_->issue(read_ple_.row_ids.data(), count, read_ple_.raw.data());
    read_ple_.active = true;
    read_ple_.collected = false;
    read_ple_.seq = bound_;
    read_ple_.pos0 = pos;
    read_ple_.total = m;
    read_ple_.consumed = 0;
    ple_prepared_rows_ = 0;
    ple_wait_needed_ = false;
}

void Qwen4::set_read_next_ple(const int32_t* tokens, int64_t pos, int n) {
    if (!tokens || n <= 0) read_next_ple_ = {};
    else read_next_ple_ = {tokens, pos, n};
}

// ---- Fused Gated Residual ----

bool Qwen4::gr_can_f16(const GrWeights& w, const float* out_inj, int n) const {
#if defined(STRATA_GPU_METAL)
    if (!q4_prefill_f16_ || !mmq_ || n < kStageRows || rows_of_ || prompt_lent_ || work_lent_) return false;
    if ((n_embd_ & 3) != 0 || !mm_rows_active(n_embd_) || !mm_rows_active(hc_dim_)) return false;
    auto dev_uses_f16 = [&](const Dev& d) -> bool {
        if (!d.p) return false;
        if (d.type == kTypeBF16) return d.n_out > 0 && mm_rows_active(d.n_in);
        if (d.type == kTypeF32) return false;
        const bool guard = half_sum_guard_ && Mmq::half_sums((int) d.type);
        return !guard && Mmq::fits((int) d.type, d.n_out, d.n_in) && mm_rows_active(d.n_in);
    };
    return w.down_inject.p
               ? dev_uses_f16(w.down_inject)
               : (dev_uses_f16(w.down) && (!w.inject.p || !out_inj || dev_uses_f16(w.inject)));
#else
    (void) w;
    (void) out_inj;
    (void) n;
    return false;
#endif
}

void Qwen4::gr_finish(const GrWeights& w, bool q_first, float* out_mixed, void* out_xq, float* out_inj, int n,
                      bool xn_is_half, void* out_xh) {
#if !defined(STRATA_GPU_METAL)
    (void) xn_is_half;
    (void) out_xh;
#endif
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
#if defined(STRATA_GPU_METAL)
    const bool metal_up_f32 =
        !xn_is_half && opt_.metal_optimize && n >= 1 && n <= 8 && hc_ == 4 && hc_lr_ == 256 &&
        n_embd_ > 0 && (n_embd_ % 32 == 0) && w.up.p && w.up.scale == 1.0f &&
        (w.up.type == 14u || w.up.type == 8u || w.up.type == 12u);
    const bool q_up = !metal_up_f32 && needs_q8(w.up) && (hc_lr_ % 32 == 0);
#else
    const bool q_up = needs_q8(w.up) && (hc_lr_ % 32 == 0);
#endif
    void* lo_xq_buf = q_up ? q8_ : nullptr;

    bool down_done = false;
    const bool try_down =
#if defined(STRATA_GPU_METAL)
        !xn_is_half && opt_.metal_optimize && (n >= 1 && n <= 8);
#else
        (n >= 1 && n <= 8 && gr_q8_cnt_ != nullptr);
#endif
    if (try_down) {
        void* const dst_lo_q8 = q_up ? gr_lo_q8_ : nullptr;
        if (w.down_inject.p && w.down_inject.scale == 1.0f && (!q_up || dst_lo_q8)) {
            down_done = q4_gr_down_silu_quant((int) w.down_inject.type, w.down_inject.p,
                                              q_first ? q8_ : nullptr, gr_xn_,
                                              gr_lo_, dst_lo_q8, out_inj, gr_q8_cnt_,
                                              hc_dim_, hc_lr_, hc_, true, n, st_);
            if (down_done) lo_xq_buf = dst_lo_q8;
        } else if (!w.down_inject.p && w.down.p && !w.inject.p && w.down.scale == 1.0f && (!q_up || dst_lo_q8)) {
            down_done = q4_gr_down_silu_quant((int) w.down.type, w.down.p,
                                              q_first ? q8_ : nullptr, gr_xn_,
                                              gr_lo_, dst_lo_q8, nullptr, gr_q8_cnt_,
                                              hc_dim_, hc_lr_, hc_, false, n, st_);
            if (down_done) lo_xq_buf = dst_lo_q8;
        }
    }
    if (!down_done)
    {
        if (w.down_inject.p) {
#if defined(STRATA_GPU_METAL)
            if (xn_is_half) lin_half(w.down_inject, gr_xn_, gr_lo_inj_, n, gr_xn_);
            else
#endif
            lin(w.down_inject, gr_xn_, gr_lo_inj_, n, q_first ? q8_ : nullptr);
            q4_gr_split_silu_quant(gr_lo_inj_, gr_lo_, lo_xq_buf, out_inj, hc_lr_, hc_, n, st_);
        } else {
#if defined(STRATA_GPU_METAL)
            if (xn_is_half) {
                lin_half(w.down, gr_xn_, gr_lo_, n, gr_xn_);
                if (w.inject.p && out_inj) lin_half(w.inject, gr_xn_, out_inj, n, gr_xn_);
            } else
#endif
            {
                lin(w.down, gr_xn_, gr_lo_, n, q_first ? q8_ : nullptr);
                if (w.inject.p && out_inj)
                    lin(w.inject, gr_xn_, out_inj, n, (q_first && needs_q8(w.inject)) ? q8_ : nullptr);
            }
            q4_gr_silu_quant(gr_lo_, lo_xq_buf, hc_lr_, hc_, n, st_);
        }
    }

#if !defined(STRATA_GPU_METAL)
    if (n >= 1 && n <= 8 && w.up.p && w.up.scale == 1.0f &&
        q4_gr_up_gate_mean_quant((int) w.up.type, w.up.p, lo_xq_buf, gr_lo_, gr_xn_, out_mixed, out_xq, gr_q8_cnt_,
                                 n_embd_, hc_, hc_lr_, n, st_)) {
        return;
    }
#else
    if (metal_up_f32 &&
        q4_gr_up_gate_mean_quant((int) w.up.type, w.up.p, nullptr, gr_lo_, gr_xn_, out_mixed, out_xq, nullptr,
                                 n_embd_, hc_, hc_lr_, n, st_)) {
        return;
    }
#endif
    lin(w.up, gr_lo_, gr_gate_, n, lo_xq_buf);
#if defined(STRATA_GPU_METAL)
    if (xn_is_half) {
        q4_gr_gate_mean_f16in(gr_xn_, gr_gate_, out_mixed, out_xh, n_embd_, hc_, n, st_);
        return;
    }
#endif
    q4_gr_gate_mean_quant(gr_xn_, gr_gate_, out_mixed, out_xq, n_embd_, hc_, n, st_);
}

bool Qwen4::try_gr_fused(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                         float* out_mixed, void* out_xq, float* out_inj, int n,
                         const Q4GrMoeCombine* moe_combine) {
#if defined(STRATA_GPU_METAL)
    const bool wide_gr = q4_metal_batch_gr_chunk_enabled() || q4_metal_gr_r16_enabled();
    const int max_rows = (!moe_combine && wide_gr) ? 64 : 8;
    if (!opt_.metal_optimize || n < 1 || n > max_rows || !gr_fused_part_ || !gr_fused_ssg_) return false;
    if (!w.norm.p || !w.up.p || w.up.scale != 1.0f) return false;
    const bool has_merged = (w.down_inject.p != nullptr);
    const Dev& wd = has_merged ? w.down_inject : w.down;
    if (!wd.p || wd.scale != 1.0f) return false;
    const bool has_inj = has_merged || (w.inject.p != nullptr);
    if (!has_merged && w.inject.p && w.inject.scale != 1.0f) return false;
    if (n > 8) {
        const size_t xq_row = out_xq ? kernels::native_q8_1_bytes(n_embd_) : 0u;
        auto run_slice = [&](int s_off, int s_m) -> bool {
            return q4_gr_fused_read(
                (int) wd.type, wd.p,
                (!has_merged && w.inject.p) ? (int) w.inject.type : 0,
                (!has_merged && w.inject.p) ? w.inject.p : nullptr,
                has_inj,
                (int) w.up.type, w.up.p,
                r_io + (size_t) s_off * (size_t) hc_ * (size_t) n_embd_,
                block_out ? (block_out + (size_t) s_off * (size_t) n_embd_) : nullptr,
                prev_inj ? (prev_inj + (size_t) s_off * (size_t) hc_) : nullptr,
                fp(w.norm),
                out_mixed + (size_t) s_off * (size_t) n_embd_,
                out_xq ? (static_cast<uint8_t*>(out_xq) + (size_t) s_off * xq_row) : nullptr,
                out_inj ? (out_inj + (size_t) s_off * (size_t) hc_) : nullptr,
                gr_fused_part_, gr_fused_ssg_,
                n_embd_, hc_, hc_lr_, s_m, rms_eps_, st_, nullptr);
        };
        const int step = q4_metal_gr_r16_enabled() ? 16 : 8;
        for (int off = 0; off < n; off += step) {
            const int m = std::min(step, n - off);
            if (m > 8) {
                if (run_slice(off, m)) continue;
                for (int sub = 0; sub < m; sub += 8) {
                    if (!run_slice(off + sub, std::min(8, m - sub))) return false;
                }
                continue;
            }
            if (!run_slice(off, m)) return false;
        }
        return true;
    }
    return q4_gr_fused_read((int) wd.type, wd.p,
                            (!has_merged && w.inject.p) ? (int) w.inject.type : 0,
                            (!has_merged && w.inject.p) ? w.inject.p : nullptr,
                            has_inj,
                            (int) w.up.type, w.up.p,
                            r_io, block_out, prev_inj, fp(w.norm),
                            out_mixed, out_xq, out_inj,
                            gr_fused_part_, gr_fused_ssg_,
                            n_embd_, hc_, hc_lr_, n, rms_eps_, st_, moe_combine);
#else
    (void) w; (void) r_io; (void) block_out; (void) prev_inj;
    (void) out_mixed; (void) out_xq; (void) out_inj; (void) n; (void) moe_combine;
    return false;
#endif
}

bool Qwen4::gr_read(const GrWeights& w, const float* r_in, float* out_mixed, void* out_xq, float* out_inj, int n,
                    void* out_xh) {
#if defined(STRATA_GPU_METAL)
    const int max_gr_fused = (q4_metal_batch_gr_chunk_enabled() || q4_metal_gr_r16_enabled()) ? 64 : 8;
    if (opt_.metal_optimize && q4_metal_gr_fused_enabled() && n >= 1 && n <= max_gr_fused &&
        try_gr_fused(w, const_cast<float*>(r_in), nullptr, nullptr, out_mixed, out_xq, out_inj, n)) {
        if (out_xq != nullptr && out_xq == xq_) gr_xq_stale_ = false;
        return false;
    }
    if (gr_can_f16(w, out_inj, n)) {
        q4_gr_norm_half(r_in, fp(w.norm), gr_xn_, n_embd_, hc_, n, rms_eps_, st_);
        gr_finish(w, false, out_mixed, out_xq, out_inj, n, true, out_xh);
        if (out_xq != nullptr && out_xq == xq_) gr_xq_stale_ = true;
        return out_xh != nullptr;
    }
#else
    (void) out_xh;
#endif
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (n_embd_ % 32 == 0);
    q4_gr_norm_quant(r_in, fp(w.norm), gr_xn_, q_first ? q8_ : nullptr, n_embd_, hc_, n, rms_eps_, st_);
    gr_finish(w, q_first, out_mixed, out_xq, out_inj, n);
    if (out_xq != nullptr && out_xq == xq_) gr_xq_stale_ = false;
    return false;
}

bool Qwen4::gr_read_after_write(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                                float* out_mixed, void* out_xq, float* out_inj, int n,
                                const Q4GrMoeCombine* moe_combine, void* out_xh) {
#if defined(STRATA_GPU_METAL)
    const int max_gr_fused = (!moe_combine && (q4_metal_batch_gr_chunk_enabled() || q4_metal_gr_r16_enabled())) ? 64 : 8;
    if (opt_.metal_optimize && q4_metal_gr_fused_enabled() && n >= 1 && n <= max_gr_fused &&
        try_gr_fused(w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, n, moe_combine)) {
        if (out_xq != nullptr && out_xq == xq_) gr_xq_stale_ = false;
        return false;
    }
    if (moe_combine) {
        q4_moe_combine_gr_write(r_io, moe_combine->sh_fo, moe_combine->sg, moe_combine->moe_d, moe_combine->moe_w,
                                nullptr, nullptr, prev_inj, nullptr, 0, n_embd_, moe_combine->n_used, hc_, n, st_);
        return gr_read(w, r_io, out_mixed, out_xq, out_inj, n, out_xh);
    }
    if (gr_can_f16(w, out_inj, n)) {
        q4_gr_write_norm_half(r_io, block_out, prev_inj, fp(w.norm), gr_xn_, n_embd_, hc_, n, rms_eps_, st_);
        gr_finish(w, false, out_mixed, out_xq, out_inj, n, true, out_xh);
        if (out_xq != nullptr && out_xq == xq_) gr_xq_stale_ = true;
        return out_xh != nullptr;
    }
#else
    (void) moe_combine;
    (void) out_xh;
#endif
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (n_embd_ % 32 == 0);
    q4_gr_write_norm_quant(r_io, block_out, prev_inj, fp(w.norm), gr_xn_, q_first ? q8_ : nullptr,
                           n_embd_, hc_, n, rms_eps_, st_);
    gr_finish(w, q_first, out_mixed, out_xq, out_inj, n);
    if (out_xq != nullptr && out_xq == xq_) gr_xq_stale_ = false;
    return false;
}

// ---- PLE N-gram Engram (blk.1) ----

void Qwen4::drain_ple_pending() {
    if (ple_ticket_pending_) {
        ple_ticket_pending_ = false;
        ple_ticket_rows_ = 0;
        if (ple_reader_ && ple_reader_->is_open()) {
            std::string ignored;
            (void) ple_reader_->collect(ple_ticket_, ignored);
        }
    }
    if (read_ple_.active) {
        const bool need_collect = !read_ple_.collected;
        read_ple_.active = false;
        read_ple_.collected = false;
        read_ple_.total = 0;
        read_ple_.consumed = 0;
        if (need_collect && ple_reader_ && ple_reader_->is_open()) {
            std::string ignored;
            (void) ple_reader_->collect(read_ple_.ticket, ignored);
        }
    }
}

void Qwen4::release_read_ple_buffers() {
    std::vector<int32_t>().swap(read_ple_.tokens);
    std::vector<uint32_t>().swap(read_ple_.row_ids);
    std::vector<uint8_t>().swap(read_ple_.raw);
}

void Qwen4::drain_ple_prefetches() {
    if (!ple_reader_ || !ple_reader_->is_open()) {
        ple_prefetch_n_ = 0;
        ple_draft_n_ = 0;
        ple_draft_pos_ = -1;
        ple_draft_bound_ = -1;
        return;
    }
    std::string ignored;
    for (int i = 0; i < ple_prefetch_n_; ++i) {
        if (ple_prefetch_[(size_t) i].active) {
            (void) ple_reader_->collect(ple_prefetch_[(size_t) i].ticket, ignored);
            ple_prefetch_[(size_t) i].active = false;
        }
    }
    ple_prefetch_n_ = 0;
    ple_draft_n_ = 0;
    ple_draft_pos_ = -1;
    ple_draft_bound_ = -1;
}

void Qwen4::dequant_ple_raw_from(const uint8_t* raw_base, float* emb_dst, int n) const {
    const size_t H = (size_t) ple_n_heads_;
    const size_t rb = ple_row_bytes_;
    auto dequant_tok = [&](int t) {
        const uint8_t* src_tok = raw_base + (size_t) t * H * rb;
        float* dst = emb_dst + (size_t) t * (size_t) ple_dim_;
        for (int h = 0; h < ple_n_heads_; ++h) {
            const uint8_t* src = src_tok + (size_t) h * rb;
            type_to_floats(ple_type_, src, dst + (size_t) h * (size_t) ple_head_dim_, ple_head_dim_);
        }
    };
    if (n >= 4 && workers_) workers_->run(n, dequant_tok);
    else for (int t = 0; t < n; ++t) dequant_tok(t);
}

void Qwen4::dequant_ple_raw(float* emb_dst, int n) const {
    dequant_ple_raw_from(ple_raw_buf_.data(), emb_dst, n);
}

void Qwen4::finish_ple_direct() {
    if (!ple_ticket_pending_) return;
    const int n = ple_ticket_rows_;
#if defined(STRATA_GPU_METAL)
    // Commit layer 0 before waiting on SSD I/O so the GPU executes layer 0 while PleReader finishes.
    ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "ple submit");
#endif
    ple_ticket_pending_ = false;
    ple_ticket_rows_ = 0;
    std::string err;
    if (!ple_reader_ || !ple_reader_->collect(ple_ticket_, err))
        throw std::runtime_error(err.empty() ? "PleReader: collect failed" : err);
    if (n <= 0) return;
    if (ple_inflight_) {
        ck(cudaEventSynchronize((cudaEvent_t) ev_ple_), "ple sync");
        ple_inflight_ = false;
    }
    dequant_ple_raw(h_ple_emb_, n);
    const size_t bytes = (size_t) n * (size_t) ple_dim_ * sizeof(float);
    ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(st_)), "ple h2d");
    ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
    ple_inflight_ = true;
    ple_wait_needed_ = false;
}

void Qwen4::prefetch_ple_draft(int32_t token, int step_idx) {
    if (!has_ple_ || !runs(ple_layer_) || !ple_reader_ || !ple_reader_->is_open()) return;
    if (step_idx < 0 || step_idx >= kMaxPlePrefetch) return;
    if (step_idx == 0) {
        drain_ple_prefetches();
        ple_draft_pos_ = pos_;
        ple_draft_bound_ = bound_;
        ple_draft_n_ = 0;
    } else if (ple_draft_pos_ != pos_ || ple_draft_bound_ != bound_ || step_idx != ple_draft_n_) {
        return;
    }
    if (ple_prefetch_n_ >= kMaxPlePrefetch) return;
    const int64_t p = pos_ + step_idx;
    const int32_t tok0 = image_at(p) ? ple_img_ : token;
    ple_draft_tok_[(size_t) step_idx] = tok0;
    ple_draft_n_ = step_idx + 1;

    const auto& rg = ple_ring_[(size_t) bound_];
    int64_t ctx[8];
    ctx[0] = (int64_t) tok0;
    bool cut = false;
    for (int s = 1; s < ple_ngram_; ++s) {
        const int64_t pp = p - s;
        int32_t pt = -1;
        if (!cut && pp >= 0) {
            pt = (pp >= pos_) ? ple_draft_tok_[(size_t) (pp - pos_)] : rg[(size_t) (pp & (kPleRing - 1))];
        }
        cut = cut || pt < 0 || pt == ple_eos_;
        ctx[s] = cut ? (int64_t) ple_eos_ : (int64_t) pt;
    }
    PlePrefetchSlot& slot = ple_prefetch_[(size_t) ple_prefetch_n_];
    for (int ng = 2; ng <= ple_ngram_; ++ng) {
        uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
        for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
        const int base = (ng - 2) * ple_per_gram_;
        for (int g = 0; g < ple_per_gram_; ++g) {
            const int h = base + g;
            const uint64_t r = mixed % ple_vocab_sizes_[(size_t) h] + ple_offsets_[(size_t) h];
            slot.rows[(size_t) h] = r < ple_table_rows_ ? (uint32_t) r : UINT32_MAX;
        }
    }
    const size_t row_id_bytes = (size_t) ple_n_heads_ * sizeof(uint32_t);
    for (int i = 0; i < ple_prefetch_n_; ++i) {
        if (std::memcmp(ple_prefetch_[(size_t) i].rows.data(), slot.rows.data(), row_id_bytes) == 0) return;
    }
    slot.ticket = ple_reader_->issue(slot.rows.data(), (size_t) ple_n_heads_, slot.raw.data());
    slot.active = true;
    ++ple_prefetch_n_;
}

void Qwen4::prepare_ple(const int32_t* tokens, int n, bool async_stream, bool direct_metal, bool upload_gpu) {
    if (!has_ple_ || !runs(ple_layer_) || n <= 0) return;
    drain_ple_pending();

#if defined(STRATA_GPU_METAL)
    if (d_ple_table_ && d_ple_ctx_ && h_ple_ctx_ && !(ple_reader_ && ple_reader_->is_open())) {
        // Zero-copy GPU PLE: host only gathers the tiny [n, ple_ngram_] token-context window (updating
        // ple_ring_ identically to CPU PLE); hash + gather + dequant run on GPU inside Qwen4::ple().
        int32_t* direct_ctx =
            (direct_metal && n < kStageRows && !async_stream) ? static_cast<int32_t*>(gpu::host_view(d_ple_ctx_)) : nullptr;
        if (!direct_ctx && ple_inflight_) {
            ck(cudaEventSynchronize((cudaEvent_t) ev_ple_), "ple ctx sync");
            ple_inflight_ = false;
        }
        int32_t* ctx_dst = direct_ctx ? direct_ctx : h_ple_ctx_;
        auto fill_ctx = [&](int t, int32_t tok0, auto&& get_prev) {
            int32_t* row = ctx_dst + (size_t) t * (size_t) ple_ngram_;
            row[0] = tok0;
            bool cut = false;
            for (int s = 1; s < ple_ngram_; ++s) {
                const int32_t pt = cut ? -1 : get_prev(s);
                cut = cut || pt < 0 || pt == ple_eos_;
                row[s] = cut ? ple_eos_ : pt;
            }
        };
        if (rows_of_) {
            std::vector<int32_t> cur((size_t) n);
            for (int r = 0; r < n; ++r) cur[(size_t) r] = tokens[r];
            for (int r = 0; r < n; ++r) {
                const int seq = rows_of_[r].seq;
                const int64_t p = rows_of_[r].pos;
                fill_ctx(r, cur[(size_t) r], [&](int s) -> int32_t {
                    const int64_t pp = p - s;
                    if (pp < 0) return -1;
                    if (r > 0 && rows_of_[r - 1].seq == seq && rows_of_[r - 1].pos == pp) return cur[(size_t) (r - 1)];
                    return ple_ring_[(size_t) seq][(size_t) (pp & (kPleRing - 1))];
                });
            }
            for (int r = 0; r < n; ++r) {
                const int seq = rows_of_[r].seq;
                const int64_t p = rows_of_[r].pos;
                ple_ring_[(size_t) seq][(size_t) (p & (kPleRing - 1))] = cur[(size_t) r];
            }
        } else {
            std::vector<int32_t> cur((size_t) n);
            for (int t = 0; t < n; ++t) cur[(size_t) t] = image_at(pos_ + t) ? ple_img_ : tokens[t];
            auto& rg = ple_ring_[(size_t) bound_];
            for (int t = 0; t < n; ++t) {
                const int64_t p = pos_ + t;
                fill_ctx(t, cur[(size_t) t], [&](int s) -> int32_t {
                    const int64_t pp = p - s;
                    if (pp < 0) return -1;
                    if (pp >= pos_) return cur[(size_t) (pp - pos_)];
                    return rg[(size_t) (pp & (kPleRing - 1))];
                });
            }
            const int first_save = std::max(0, n - kPleRing);
            for (int t = first_save; t < n; ++t) rg[(size_t) ((pos_ + t) & (kPleRing - 1))] = cur[(size_t) t];
        }
        if (direct_ctx) {
            ple_inflight_ = false;
            ple_wait_needed_ = false;
            return;
        }
        const size_t ctx_bytes = (size_t) n * (size_t) ple_ngram_ * sizeof(int32_t);
        if (async_stream && ple_stream_) {
            ck(cudaMemcpyAsync(d_ple_ctx_, h_ple_ctx_, ctx_bytes, cudaMemcpyHostToDevice, cs(ple_stream_)),
               "ple ctx h2d");
            ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(ple_stream_)), "ev_ple");
            ple_inflight_ = true;
            ple_wait_needed_ = true;
        } else {
            ck(cudaMemcpyAsync(d_ple_ctx_, h_ple_ctx_, ctx_bytes, cudaMemcpyHostToDevice, cs(st_)), "ple ctx h2d");
            ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
            ple_inflight_ = true;
            ple_wait_needed_ = false;
        }
        return;
    }
#endif

    auto hash_token = [&](int t, int32_t tok0, auto&& get_prev) {
        int64_t ctx[8];
        ctx[0] = (int64_t) tok0;
        bool cut = false;
        for (int s = 1; s < ple_ngram_; ++s) {
            const int32_t pt = cut ? -1 : get_prev(s);
            cut = cut || pt < 0 || pt == ple_eos_;
            ctx[s] = cut ? (int64_t) ple_eos_ : (int64_t) pt;
        }
        int64_t* dst = ple_idx_.data() + (size_t) t * (size_t) ple_n_heads_;
        for (int ng = 2; ng <= ple_ngram_; ++ng) {
            uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
            for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
            const int base = (ng - 2) * ple_per_gram_;
            for (int g = 0; g < ple_per_gram_; ++g) {
                const int h = base + g;
                dst[h] = (int64_t) (mixed % ple_vocab_sizes_[(size_t) h] + ple_offsets_[(size_t) h]);
            }
        }
    };

    if (rows_of_) {
        std::vector<int32_t> cur((size_t) n);
        for (int r = 0; r < n; ++r) cur[(size_t) r] = tokens[r];
        for (int r = 0; r < n; ++r) {
            const int seq = rows_of_[r].seq;
            const int64_t p = rows_of_[r].pos;
            hash_token(r, cur[(size_t) r], [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                if (r > 0 && rows_of_[r - 1].seq == seq && rows_of_[r - 1].pos == pp) return cur[(size_t) (r - 1)];
                return ple_ring_[(size_t) seq][(size_t) (pp & (kPleRing - 1))];
            });
        }
        for (int r = 0; r < n; ++r) {
            const int seq = rows_of_[r].seq;
            const int64_t p = rows_of_[r].pos;
            ple_ring_[(size_t) seq][(size_t) (p & (kPleRing - 1))] = cur[(size_t) r];
        }
    } else {
        std::vector<int32_t> cur((size_t) n);
        for (int t = 0; t < n; ++t) cur[(size_t) t] = image_at(pos_ + t) ? ple_img_ : tokens[t];
        auto& rg = ple_ring_[(size_t) bound_];
        for (int t = 0; t < n; ++t) {
            const int64_t p = pos_ + t;
            hash_token(t, cur[(size_t) t], [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                if (pp >= pos_) return cur[(size_t) (pp - pos_)];
                return rg[(size_t) (pp & (kPleRing - 1))];
            });
        }
        const int first_save = std::max(0, n - kPleRing);
        for (int t = first_save; t < n; ++t) rg[(size_t) ((pos_ + t) & (kPleRing - 1))] = cur[(size_t) t];
    }

#if defined(STRATA_GPU_METAL)
    // On unified memory, begin_step() runs immediately after cudaStreamSynchronize(st_), so small
    // PLE embeddings can be written directly into ple_emb_'s shared host view with zero copy2/event sync.
    float* direct_dst = (direct_metal && n < kStageRows && !async_stream)
                            ? static_cast<float*>(gpu::host_view(ple_emb_))
                            : nullptr;
#else
    (void) direct_metal;
    float* direct_dst = nullptr;
#endif

    if (ple_reader_ && ple_reader_->is_open()) {
        const size_t H = (size_t) ple_n_heads_;
        const size_t rb = ple_row_bytes_;
        const size_t count = (size_t) n * H;
        if (count > ple_row_ids_.size()) {
            ple_row_ids_.resize(count);
            ple_raw_buf_.resize(count * rb);
        }
        for (size_t i = 0; i < count; ++i) {
            const int64_t r = ple_idx_[i];
            ple_row_ids_[i] = (r >= 0 && (uint64_t) r < ple_table_rows_) ? (uint32_t) r : UINT32_MAX;
        }
        if (async_stream) {
            drain_ple_prefetches();
            ple_ticket_ = ple_reader_->issue(ple_row_ids_.data(), count, ple_raw_buf_.data());
            ple_ticket_pending_ = true;
            ple_ticket_rows_ = n;
            ple_wait_needed_ = false;
            return;
        }

        if (ple_prefetch_n_ > 0 && n <= kMaxPlePrefetch) {
            bool slot_ok[kMaxPlePrefetch] = {};
            const int np = ple_prefetch_n_;
            for (int s = 0; s < np; ++s) {
                PlePrefetchSlot& slot = ple_prefetch_[(size_t) s];
                if (slot.active) {
                    std::string perr;
                    slot_ok[s] = ple_reader_->collect(slot.ticket, perr);
                    slot.active = false;
                }
            }
            const size_t tok_id_bytes = H * sizeof(uint32_t);
            const size_t tok_raw_bytes = H * rb;
            int miss_toks[kMaxPlePrefetch];
            int n_miss = 0;
            ple_miss_ids_.clear();
            for (int t = 0; t < n; ++t) {
                const uint32_t* tids = ple_row_ids_.data() + (size_t) t * H;
                int matched = -1;
                for (int s = 0; s < np; ++s) {
                    if (slot_ok[s] && std::memcmp(ple_prefetch_[(size_t) s].rows.data(), tids, tok_id_bytes) == 0) {
                        matched = s;
                        break;
                    }
                }
                if (matched >= 0) {
                    std::memcpy(ple_raw_buf_.data() + (size_t) t * tok_raw_bytes,
                                ple_prefetch_[(size_t) matched].raw.data(), tok_raw_bytes);
                } else {
                    miss_toks[n_miss++] = t;
                    ple_miss_ids_.insert(ple_miss_ids_.end(), tids, tids + H);
                }
            }
            ple_prefetch_n_ = 0;
            ple_draft_n_ = 0;
            ple_draft_pos_ = -1;
            ple_draft_bound_ = -1;
            if (n_miss > 0) {
                const size_t mcount = (size_t) n_miss * H;
                if (ple_miss_raw_.size() < mcount * rb) ple_miss_raw_.resize(mcount * rb);
                const auto tkt = ple_reader_->issue(ple_miss_ids_.data(), mcount, ple_miss_raw_.data());
                std::string err;
                if (!ple_reader_->collect(tkt, err)) throw std::runtime_error(err);
                for (int k = 0; k < n_miss; ++k) {
                    std::memcpy(ple_raw_buf_.data() + (size_t) miss_toks[k] * tok_raw_bytes,
                                ple_miss_raw_.data() + (size_t) k * tok_raw_bytes, tok_raw_bytes);
                }
            }
        } else {
            drain_ple_prefetches();
            const auto tkt = ple_reader_->issue(ple_row_ids_.data(), count, ple_raw_buf_.data());
            std::string err;
            if (!ple_reader_->collect(tkt, err)) throw std::runtime_error(err);
        }

        if (!direct_dst && ple_inflight_) {
            ck(cudaEventSynchronize((cudaEvent_t) ev_ple_), "ple sync");
            ple_inflight_ = false;
        }
        float* emb_dst = direct_dst ? direct_dst : h_ple_emb_;
        dequant_ple_raw(emb_dst, n);
        if (direct_dst) {
            ple_inflight_ = false;
            ple_wait_needed_ = false;
            return;
        }
        const size_t bytes = (size_t) n * (size_t) ple_dim_ * sizeof(float);
        if (n < kStageRows) {
            copy2(h_ple_emb_, ple_emb_, n * ple_dim_, nullptr, nullptr, 0, st_);
            ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
            ple_inflight_ = true;
            ple_wait_needed_ = false;
        } else {
            ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(st_)), "ple h2d");
            ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
            ple_inflight_ = true;
            ple_wait_needed_ = false;
        }
        return;
    }

    if (ple_inflight_) {
        ck(cudaEventSynchronize((cudaEvent_t) ev_ple_), "ple sync");
        ple_inflight_ = false;
    }
    float* emb_dst = direct_dst ? direct_dst : h_ple_emb_;
    auto dequant_tok = [&](int t) {
        const int64_t* idx = ple_idx_.data() + (size_t) t * (size_t) ple_n_heads_;
        float* dst = emb_dst + (size_t) t * (size_t) ple_dim_;
        for (int h = 0; h < ple_n_heads_; ++h) {
            const uint8_t* src = ple_table_ + (size_t) idx[h] * ple_row_bytes_;
            type_to_floats(ple_type_, src, dst + (size_t) h * (size_t) ple_head_dim_, ple_head_dim_);
        }
    };
    if (n >= 4 && workers_) workers_->run(n, dequant_tok);
    else for (int t = 0; t < n; ++t) dequant_tok(t);

    if (direct_dst || !upload_gpu) {
        ple_inflight_ = false;
        ple_wait_needed_ = false;
        return;
    }

    const size_t bytes = (size_t) n * (size_t) ple_dim_ * sizeof(float);
    if (n < kStageRows) {
        copy2(h_ple_emb_, ple_emb_, n * ple_dim_, nullptr, nullptr, 0, st_);
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = false;
    } else if (async_stream && ple_stream_) {
        ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(ple_stream_)), "ple h2d");
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(ple_stream_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = true;
    } else {
        ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(st_)), "ple h2d");
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = false;
    }
}

void Qwen4::ple(Block& B, int n) {
    if (!recording_) {
        if (!rows_of_ && read_ple_.active && read_ple_.seq == bound_ &&
            pos_ == read_ple_.pos0 + read_ple_.consumed && n > 0 && read_ple_.consumed + n <= read_ple_.total) {
            if (!read_ple_.collected) {
#if defined(STRATA_GPU_METAL)
                // Commit all preceding packs of layer 0 before collecting the full-read PLE I/O batch.
                ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "ple submit");
#endif
                read_ple_.collected = true;
                std::string err;
                if (!ple_reader_ || !ple_reader_->collect(read_ple_.ticket, err)) {
                    read_ple_.active = false;
                    throw std::runtime_error(err.empty() ? "PleReader: collect failed" : err);
                }
            }
            auto& rg = ple_ring_[(size_t) bound_];
            const int first_save = std::max(0, n - kPleRing);
            for (int t = first_save; t < n; ++t) {
                rg[(size_t) ((pos_ + t) & (kPleRing - 1))] = read_ple_.tokens[(size_t) (read_ple_.consumed + t)];
            }
            if (ple_inflight_) {
                ck(cudaEventSynchronize((cudaEvent_t) ev_ple_), "ple sync");
                ple_inflight_ = false;
            }
            const size_t tok_raw_bytes = (size_t) ple_n_heads_ * ple_row_bytes_;
            dequant_ple_raw_from(read_ple_.raw.data() + (size_t) read_ple_.consumed * tok_raw_bytes, h_ple_emb_, n);
            const size_t bytes = (size_t) n * (size_t) ple_dim_ * sizeof(float);
            ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(st_)), "ple h2d");
            ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
            ple_inflight_ = true;
            ple_wait_needed_ = false;
            read_ple_.consumed += n;
            if (read_ple_.consumed >= read_ple_.total) read_ple_.active = false;
            ple_prepared_rows_ = 0;
        } else {
            if (read_ple_.active && (rows_of_ || read_ple_.seq != bound_ ||
                                     pos_ + n > read_ple_.pos0 + read_ple_.total ||
                                     pos_ != read_ple_.pos0 + read_ple_.consumed)) {
                drain_ple_pending();
            }
            if (ple_prepared_rows_ >= n) {
                if (ple_ticket_pending_) {
                    finish_ple_direct();
                }
                if (ple_wait_needed_) {
                    ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ple_, 0), "wait ple");
                    ple_wait_needed_ = false;
                }
                ple_prepared_rows_ -= n;
            } else {
                prepare_ple(tok_, n, false);
                ple_prepared_rows_ = 0;
            }
        }
    }
#if defined(STRATA_GPU_METAL)
    if (d_ple_table_ && d_ple_ctx_ && d_ple_mult_ && d_ple_offsets_ && d_ple_vocab_sizes_) {
        q4_ple_gather_dequant(d_ple_table_, ple_type_, ple_row_bytes_, ple_table_rows_, d_ple_ctx_, d_ple_mult_,
                              d_ple_offsets_, d_ple_vocab_sizes_, ple_emb_, ple_ngram_, ple_per_gram_, ple_n_heads_,
                              ple_head_dim_, n, st_);
    }
#endif
    lin_pair(B.ple_key, B.ple_value, ple_emb_, ple_k_, ple_v_, n, nullptr);
    q4_ple_gate_norm(ple_k_, ple_v_, r_, fp(B.ple_norm_key), fp(B.ple_norm_query), fp(B.ple_norm_conv),
                     ple_gated_, ple_conv_in_, n_embd_, hc_, n, rms_eps_, st_);
    if (rows_of_) {
        SeqStates ss;
        ss.snap_fmt = (int) snap_dtype_;
        ss.snap_ovf = d_snap_ovf_;
        for (int i = 0, m; i < n && ss.n < SeqStates::kMax; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            ss.first[ss.n] = i;
            ss.rows[ss.n] = m;
            ss.state[ss.n] = seq_state(s, B.ple_hist);
            ss.snap[ss.n++] = snap ? snap_ptr(snap, (size_t) (B.ple_hist - state_)) : nullptr;
        }
        if (n <= SeqStates::kMax) {
            q4_ple_conv_res_seqs(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), ss, r_, hc_dim_, ple_conv_k_, ple_dil_, st_);
        } else {
            for (int i = 0, m; i < n; i += m) {
                const int s = rows_of_[i].seq;
                m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
                float* snap = rows_of_[i].snap;
                const size_t off = (size_t) i * (size_t) hc_dim_;
                q4_ple_conv_res(ple_conv_in_ + off, ple_gated_ + off, fp(B.ple_conv1d),
                                seq_state(s, B.ple_hist), r_ + off, hc_dim_, ple_conv_k_, ple_dil_, m, st_,
                                snap ? snap_ptr(snap, (size_t) (B.ple_hist - state_)) : nullptr, snap_stride_,
                                snap ? 1u : 0u, (int) snap_dtype_, d_snap_ovf_);
            }
        }
    } else {
        q4_ple_conv_res(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), B.ple_hist, r_, hc_dim_, ple_conv_k_, ple_dil_,
                        n, st_, snap_bits_ ? snap_ptr(snap_at_, (size_t) (B.ple_hist - state_)) : nullptr, snap_stride_,
                        snap_bits_, (int) snap_dtype_, d_snap_ovf_);
    }
    if (!recording_ && !rows_of_ && !read_ple_.active && read_next_ple_.tokens && read_next_ple_.n > 0 &&
        ple_reader_ && ple_reader_->is_open()) {
        const ReadNextPle nxt = read_next_ple_;
        read_next_ple_ = {};
        struct PosGuard {
            int64_t& p;
            int64_t saved;
            ~PosGuard() { p = saved; }
        } guard{pos_, pos_};
        pos_ = nxt.pos;
        prepare_ple(nxt.tokens, nxt.n, /*async_stream=*/true, /*direct_metal=*/false);
        ple_prepared_rows_ = nxt.n;
    }
}

// ---- PLE Background Page Warmup & Mixed-Type Projection Helper ----

void Qwen4::on_loaded() {
#if defined(STRATA_GPU_METAL)
    // Register zero-copy GPU PLE FIRST (in case coalescing with token_embd updates d_tok_embd_),
    // then rebind DFlash2 with the final stable d_tok_embd_ GPU pointer.
    if (metal_gpu_ple_enabled() && has_ple_ && runs(ple_layer_) && !ple_reader_ && ple_table_ && d_ple_ctx_ &&
        q4_metal_gather_type_supported(ple_type_)) {
        const size_t ple_bytes = (size_t) ple_table_rows_ * ple_row_bytes_;
        metal_register_nocopy(&d_ple_table_, ple_table_, ple_bytes, size_t(4) << 30, "PLE table");
    }
    if (df2_ && d_tok_embd_) {
        std::string err;
        bool bound_ok = false;
        switch (tok_type_) {
        case 0u: case 1u: case 2u: case 6u: case 8u:
        case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
            bound_ok = df2_->bind_device_embed(d_tok_embd_, tok_type_, n_vocab_, err);
            break;
        default:
            if (q4_metal_gather_type_supported(tok_type_)) {
                const void* dev = d_tok_embd_;
                const uint32_t tt = tok_type_;
                const size_t trow = tok_row_;
                const uint64_t nv = (uint64_t) n_vocab_;
                const int ne = n_embd_;
                bound_ok = df2_->bind_embed_fn(
                    [dev, tt, trow, nv, ne](const int32_t* tok_dev, int n, float* out_dev, void* stream) {
                        q4_embed_gather(dev, tt, trow, nv, tok_dev, out_dev, ne, 1, n, 1.0f, stream);
                    },
                    err);
            }
            break;
        }
        if (bound_ok) {
            if (!df2_->prepare(df2_->landing(), err)) {
                throw std::runtime_error("failed to re-prepare DFlash2 graphs after GPU embed bind: " + err);
            }
            if (df2_early_commit_) {
                std::string werr;
                if (!df2_->warm_commit(werr)) {
                    df2_early_commit_ = false;
                    std::fprintf(stderr, "strata-poly: DFlash2 early commit re-warm failed (%s); disabled\n",
                                 werr.c_str());
                }
            }
            std::fprintf(stderr, "strata-poly: DFlash2 bound zero-copy GPU token_embd (type=%u)\n", tok_type_);
        }
    }
#endif
    if (has_ple_ && runs(ple_layer_) && !ple_reader_) start_ple_warmer();
}

void Qwen4::start_ple_warmer() {
    if (!has_ple_ || ple_reader_ || !ple_table_ || ple_table_rows_ == 0 || ple_row_bytes_ == 0 ||
        ple_warmer_.joinable())
        return;
    const size_t total = saturating_mul_sz((size_t) ple_table_rows_, ple_row_bytes_);
    const size_t avail = host_ram_available();
    const size_t pending_cold = pending_cold_expert_ram_bytes();
    // Only warm once load() has finished sizing VRAM/RAM experts and only when the host comfortably
    // holds the entire PLE table alongside pending cold routed experts plus >= 4 GiB headroom.
    if (!should_warm_ple_table(avail, total, pending_cold)) return;
    ple_warm_stop_.store(false, std::memory_order_relaxed);
    const uint8_t* base = ple_table_;
    ple_warmer_ = std::thread([this, base, total] {
        constexpr size_t kChunk = size_t(4) << 20;
#if defined(__APPLE__)
        const size_t pg = (size_t) std::max<long>(getpagesize(), 4096);
#else
        constexpr size_t pg = 4096;
#endif
        volatile uint8_t sink = 0;
        for (size_t off = 0; off < total; off += kChunk) {
            if (ple_warm_stop_.load(std::memory_order_relaxed)) break;
            const size_t len = std::min(kChunk, total - off);
#if defined(__linux__) || defined(__APPLE__)
            const uintptr_t a = (uintptr_t) (base + off) & ~(uintptr_t) (pg - 1);
            const uintptr_t b = (uintptr_t) (base + off + len);
            if (b > a) (void) madvise((void*) a, b - a, MADV_WILLNEED);
#endif
            for (size_t i = 0; i < len; i += pg) sink ^= base[off + i];
        }
        (void) sink;
    });
}

void Qwen4::stop_ple_warmer() {
    ple_warm_stop_.store(true, std::memory_order_relaxed);
    if (ple_warmer_.joinable()) ple_warmer_.join();
}

bool Qwen4::lin_mixed(const Dev* const* ws, float* const* ys, int count, int n) {
#if defined(STRATA_GPU_METAL)
    static const bool wide_enabled = [] {
        const char* v = std::getenv("STRATA_METAL_MULR16");
        return q4_metal_is_apple10() && v != nullptr &&
               (std::strcmp(v, "1") == 0 || std::strcmp(v, "all") == 0);
    }();
    const int max_rows = wide_enabled ? 64 : 8;
    const void* const xq_in = q8_xq();
    if (!opt_.metal_optimize || !ws || !ws[0] || !xq_in || n < 1 || n > max_rows || count < 2 || count > 8 ||
        (!wide_enabled && mmq_ && n >= kStageRows))
        return false;
    const int n_in = ws[0]->n_in;
    const int t0 = (int) ws[0]->type;
    kernels::NativeMmvqMany m{};
    for (int i = 0; i < count; ++i) {
        const Dev* w = ws[i];
        if (!w || !w->p || w->type == kTypeF32 || w->type == kTypeBF16 || w->scale != 1.0f || w->n_in != n_in ||
            (int) w->type != t0)
            return false;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq_in;
        m.y[i] = ys[i];
        m.n_out[i] = w->n_out;
    }
    m.count = count;
    if (n == 1) {
        if (kernels::native_mmvq_many_fits(t0, m, n_in)) {
            kernels::native_mmvq_many(t0, m, n_in, st_);
            return true;
        }
        return false;
    }
    if (n <= 16 && kernels::native_mmvq_many_rows_fits(t0, m, n_in, n)) {
        kernels::native_mmvq_many_rows(t0, m, n_in, n, st_);
        return true;
    }
    if (n > 8) {
        const int step = kernels::native_mmvq_many_rows_fits(t0, m, n_in, 16) ? 16 : 8;
        if (kernels::native_mmvq_many_rows_fits(t0, m, n_in, step)) {
            const size_t token_b = kernels::native_q8_1_bytes(n_in);
            for (int off = 0; off < n; off += step) {
                const int chunk = std::min(step, n - off);
                kernels::NativeMmvqMany mc = m;
                for (int i = 0; i < count; ++i) {
                    mc.x_q8_1[i] = static_cast<const uint8_t*>(xq_in) + (size_t) off * token_b;
                    mc.y[i] = ys[i] + (size_t) off * (size_t) ws[i]->n_out;
                }
                kernels::native_mmvq_many_rows(t0, mc, n_in, chunk, st_);
            }
            return true;
        }
    }
    return false;
#else
    if (!xq_ || n < 1 || n > 8 || count < 2 || count > 8) return false;
    const int n_in = ws[0]->n_in;
    kernels::NativeMmvqMany m{};
    int types[8];
    bool same_type = true;
    const int b6 = kernels::native_mmvq_b6_rows();
    bool has_large_b6 = false;
    for (int i = 0; i < count; ++i) {
        const Dev* w = ws[i];
        if (!w || !w->p || w->type == kTypeF32 || w->type == kTypeBF16 || w->scale != 1.0f || w->n_in != n_in)
            return false;
        const int tp = (int) w->type;
        if (b6 > 0 && n >= 2 && w->n_out >= 1024 && (tp == 12 || tp == 13 || tp == 14 || tp == 23))
            has_large_b6 = true;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq_;
        m.y[i] = ys[i];
        m.n_out[i] = w->n_out;
        types[i] = tp;
        same_type = same_type && (tp == types[0]);
    }
    m.count = count;
    if (n == 1) {
        if (same_type && kernels::native_mmvq_many_fits(types[0], m, n_in)) {
            kernels::native_mmvq_many(types[0], m, n_in, st_);
            return true;
        }
        if (kernels::native_mmvq_mixed_fits(types, m, n_in))
            return kernels::native_mmvq_mixed(types, m, n_in, st_);
        return false;
    }
    if (count == 2 && same_type &&
        kernels::native_mmvq_pair(types[0], m.w[0], m.w[1], xq_, m.y[0], m.y[1], n_in, m.n_out[0], n, st_, m.n_out[1]))
        return true;
    if (!has_large_b6 && kernels::native_mmvq_mixed_rows_fits(types, m, n_in, n))
        return kernels::native_mmvq_mixed_rows(types, m, n_in, n, st_);
    return false;
#endif
}

// ---- Gated Delta Net (sigmoid output gate) ----

void Qwen4::gdn(Block& B, int n) {
    const void* const attn_xh = std::exchange(gr_attn_xh_, nullptr);
    (void) attn_xh;
    // Fast fused decode/verify path (n < 16, merged qkv_gate + beta_alpha, s_dim == 128, single sequence):
    // replaces 2x q4_split_2d + conv4_silu + gdn_norm + gdn_gates + gdn_state + gdn_out + B.wo Q8_1 quant
    // (8 launches -> 3 launches, eliminating 150 launches/step and all intermediate split/quant DRAM traffic).
    if (!rows_of_ && B.wqkv_gate.p && B.beta_alpha.p && s_dim_ == 128 && n < 16) {
        const Dev* ws[2] = {&B.wqkv_gate, &B.beta_alpha};
        float* ys[2] = {qkv_gate_, beta_alpha_};
        if (!lin_mixed(ws, ys, 2, n)) {
#if defined(STRATA_GPU_METAL)
            const bool par_gdn = q4_metal_parallel_waves_enabled() && n < kStageRows && xq_ != nullptr &&
                                 B.wqkv_gate.scale == 1.0f && B.beta_alpha.scale == 1.0f;
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_gdn);
#endif
            lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_);
            lin(B.beta_alpha, xn_, beta_alpha_, n, xq_);
        }
        const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                          !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                          (d_inner_ % 32 == 0);
        q4_gdn_decode_fused(qkv_gate_, beta_alpha_, fp(B.conv), B.past, qkv_, alpha_, beta_,
                            fp(B.dt), fp(B.a), B.s, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                            s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                            snap_bits_ ? snap_ptr(snap_at_, (size_t) (B.past - state_)) : nullptr,
                            snap_bits_ ? snap_ptr(snap_at_, (size_t) (B.s - state_)) : nullptr,
                            snap_stride_, snap_bits_, (int) snap_dtype_, d_snap_ovf_);
        lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
        return;
    }
#if defined(STRATA_GPU_METAL)
    if (rows_of_ && opt_.metal_optimize && B.wqkv_gate.p && B.beta_alpha.p && s_dim_ == 128 && n < 16) {
        SeqStates conv, delta;
        conv.snap_fmt = delta.snap_fmt = (int) snap_dtype_;
        conv.snap_ovf = delta.snap_ovf = d_snap_ovf_;
        bool fits = true;
        for (int i = 0, m; i < n; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            if (conv.n >= 16) {
                fits = false;
                break;
            }
            float* snap = rows_of_[i].snap;
            for (SeqStates* q : {&conv, &delta}) {
                q->first[q->n] = i;
                q->rows[q->n] = m;
            }
            conv.state[conv.n] = seq_state(s, B.past);
            conv.snap[conv.n++] = snap ? snap_ptr(snap, (size_t) (B.past - state_)) : nullptr;
            delta.state[delta.n] = seq_state(s, B.s);
            delta.snap[delta.n++] = snap ? snap_ptr(snap, (size_t) (B.s - state_)) : nullptr;
        }
        if (fits && conv.n >= 1 && conv.n <= 16) {
            const Dev* ws[2] = {&B.wqkv_gate, &B.beta_alpha};
            float* ys[2] = {qkv_gate_, beta_alpha_};
            if (!lin_mixed(ws, ys, 2, n)) {
                lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_);
                lin(B.beta_alpha, xn_, beta_alpha_, n, xq_);
            }
            const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                              !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                              (d_inner_ % 32 == 0);
            q4_gdn_decode_fused_seqs(qkv_gate_, beta_alpha_, fp(B.conv), conv, qkv_, alpha_, beta_,
                                     fp(B.dt), fp(B.a), delta, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                     s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, snap_stride_);
            lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
            return;
        }
    }
    // Opt-in wide multi-sequence fused GDN decode (STRATA_METAL_BATCH_GDN_WIDE=1): covers batch=8..32 --batch-mtp
    // (n = 16..64 rows, chunking by <= 32 sequences without splitting any same-sequence MTP pair).
    if (rows_of_ && opt_.metal_optimize && q4_metal_batch_gdn_wide_enabled() && B.wqkv_gate.p && B.beta_alpha.p &&
        s_dim_ == 128 && n >= 16 && n <= 64) {
        bool fits = true;
        for (int i = 0, m; i < n; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            if (i + m < n && rows_of_[i + m].seq == s) {
                fits = false;
                break;
            }
        }
        if (fits) {
            const Dev* ws[2] = {&B.wqkv_gate, &B.beta_alpha};
            float* ys[2] = {qkv_gate_, beta_alpha_};
            if (!lin_mixed(ws, ys, 2, n)) {
                const bool par_gdn = q4_metal_parallel_waves_enabled() && n < kStageRows && xq_ != nullptr &&
                                     B.wqkv_gate.scale == 1.0f && B.beta_alpha.scale == 1.0f;
                gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_gdn);
                lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_);
                lin(B.beta_alpha, xn_, beta_alpha_, n, xq_);
            }
            const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                              !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                              (d_inner_ % 32 == 0);
            const size_t q8_row_b = q_wo ? kernels::native_q8_1_bytes(d_inner_) : 0u;
            for (int off = 0; off < n; ) {
                SeqStates conv, delta;
                conv.snap_fmt = delta.snap_fmt = (int) snap_dtype_;
                conv.snap_ovf = delta.snap_ovf = d_snap_ovf_;
                int end = off;
                while (end < n && conv.n < SeqStates::kMax) {
                    const int s = rows_of_[end].seq;
                    const int m = (end + 1 < n && rows_of_[end + 1].seq == s) ? 2 : 1;
                    float* snap = rows_of_[end].snap;
                    for (SeqStates* q : {&conv, &delta}) {
                        q->first[q->n] = end - off;
                        q->rows[q->n] = m;
                    }
                    conv.state[conv.n] = seq_state(s, B.past);
                    conv.snap[conv.n++] = snap ? snap_ptr(snap, (size_t) (B.past - state_)) : nullptr;
                    delta.state[delta.n] = seq_state(s, B.s);
                    delta.snap[delta.n++] = snap ? snap_ptr(snap, (size_t) (B.s - state_)) : nullptr;
                    end += m;
                }
                const int cnt = end - off;
                q4_gdn_decode_fused_seqs(
                    qkv_gate_ + (size_t) off * (size_t) (conv_dim_ + d_inner_),
                    beta_alpha_ + (size_t) off * (size_t) (2 * v_heads_),
                    fp(B.conv), conv,
                    qkv_ + (size_t) off * (size_t) conv_dim_,
                    alpha_ + (size_t) off * (size_t) v_heads_,
                    beta_ + (size_t) off * (size_t) v_heads_,
                    fp(B.dt), fp(B.a), delta, fp(B.o_norm),
                    gated_ + (size_t) off * (size_t) d_inner_,
                    q_wo ? (static_cast<uint8_t*>(q8_) + (size_t) off * q8_row_b) : nullptr,
                    s_dim_, v_heads_, k_heads_, cnt, rms_eps_, st_, snap_stride_);
                off = end;
            }
            lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
            return;
        }
    }
#endif

    const void* gdn_xh = nullptr;
#if defined(STRATA_GPU_METAL)
    if (q4_prefill_f16_ && !half_sum_guard_ && n >= kStageRows && !rows_of_ && mm_rows_active(n_embd_)) {
        gdn_xh = attn_xh ? attn_xh : prepare_half_x(xn_, n_embd_, n, true);
    }
#endif
    const void* const xq_in = q8_xq();
    float* proj = proj_;
    float* z = z_;
    if (B.wqkv_gate.p) {
        if (gdn_xh) lin_half(B.wqkv_gate, xn_, qkv_gate_, n, gdn_xh);
        else lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_in);
        if (n == 1) {
            proj = qkv_gate_;
            z = qkv_gate_ + conv_dim_;
        } else {
            q4_split_2d(qkv_gate_, proj_, z_, conv_dim_, d_inner_, n, st_);
        }
    } else {
        if (gdn_xh) {
            lin_half(B.wqkv, xn_, proj_, n, gdn_xh);
            lin_half(B.wz, xn_, z_, n, gdn_xh);
        } else {
            lin_pair(B.wqkv, B.wz, xn_, proj_, z_, n, xq_in);
        }
    }

    float* alpha = alpha_;
    float* beta = beta_;
    if (B.beta_alpha.p) {
        if (gdn_xh) lin_half(B.beta_alpha, xn_, beta_alpha_, n, gdn_xh);
        else lin(B.beta_alpha, xn_, beta_alpha_, n, xq_in);
        // CRITICAL: ssm_beta_alpha.weight stores beta FIRST [0..v_heads-1], alpha SECOND [v_heads..2*v_heads-1]!
        if (n == 1) {
            beta = beta_alpha_;
            alpha = beta_alpha_ + v_heads_;
        } else {
            q4_split_2d(beta_alpha_, beta_, alpha_, v_heads_, v_heads_, n, st_);
        }
    } else {
        if (gdn_xh) {
            lin_half(B.alpha, xn_, alpha_, n, gdn_xh);
            lin_half(B.beta, xn_, beta_, n, gdn_xh);
        } else {
            lin_pair(B.alpha, B.beta, xn_, alpha_, beta_, n, xq_in);
        }
    }

    if (rows_of_) {
#if !defined(STRATA_GPU_METAL)
        SeqStates conv, delta;
        conv.snap_fmt = delta.snap_fmt = (int) snap_dtype_;
        conv.snap_ovf = delta.snap_ovf = d_snap_ovf_;
        for (int i = 0, m; i < n && conv.n < SeqStates::kMax; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            for (SeqStates* q : {&conv, &delta}) {
                q->first[q->n] = i;
                q->rows[q->n] = m;
            }
            conv.state[conv.n] = seq_state(s, B.past);
            conv.snap[conv.n++] = snap ? snap_ptr(snap, (size_t) (B.past - state_)) : nullptr;
            delta.state[delta.n] = seq_state(s, B.s);
            delta.snap[delta.n++] = snap ? snap_ptr(snap, (size_t) (B.s - state_)) : nullptr;
        }
        if (n <= SeqStates::kMax) {
            conv4_silu_seqs(proj, conv, fp(B.conv), qkv_, conv_dim_, st_);
            gdn_step_seqs_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), delta, z, fp(B.o_norm), gated_,
                                  s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
            lin(B.wo, gated_, ao_, n);
            return;
        }
#endif
        for (int i = 0, m; i < n; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            const size_t c = (size_t) i * conv_dim_, h = (size_t) i * v_heads_, d = (size_t) i * d_inner_;
            conv4_silu(proj + c, seq_state(s, B.past), fp(B.conv), qkv_ + c, conv_dim_, m, st_,
                       snap ? snap_ptr(snap, (size_t) (B.past - state_)) : nullptr, snap_stride_, snap ? 1u : 0u,
                       (int) snap_dtype_, d_snap_ovf_);
            gdn_step_sigmoid(qkv_ + c, alpha + h, beta + h, fp(B.dt), fp(B.a), seq_state(s, B.s), z + d,
                             fp(B.o_norm), gated_ + d, s_dim_, v_heads_, k_heads_, m, rms_eps_, st_,
                             snap ? snap_ptr(snap, (size_t) (B.s - state_)) : nullptr, snap_stride_, snap ? 1u : 0u,
                             (int) snap_dtype_, d_snap_ovf_);
        }
        lin(B.wo, gated_, ao_, n);
        return;
    }

    conv4_silu(proj, B.past, fp(B.conv), qkv_, conv_dim_, n, st_,
               snap_bits_ ? snap_ptr(snap_at_, (size_t) (B.past - state_)) : nullptr, snap_stride_, snap_bits_,
               (int) snap_dtype_, d_snap_ovf_);
#ifdef STRATA_POLY_GDN_MMA
    if (!(gdn_mma_.enabled() && !recording_ &&
          gdn_mma_step_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), B.s, z, fp(B.o_norm), gated_,
                               s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, snap_bits_ != 0)))
#endif
    gdn_step_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), B.s, z, fp(B.o_norm), gated_,
                     s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                     snap_bits_ ? snap_ptr(snap_at_, (size_t) (B.s - state_)) : nullptr, snap_stride_, snap_bits_,
                     (int) snap_dtype_, d_snap_ovf_);
    lin(B.wo, gated_, ao_, n);
}

// ---- IMRoPE positions (identical to Qwen3.5) ----

void Qwen4::turn_of(int64_t row, int32_t* thw) const {
    int64_t p = row;
    for (const Image& im : images_) {
        if (row < im.at) break;
        const int64_t ny = (im.n + im.nx - 1) / im.nx, span = std::max<int64_t>(im.nx, ny);
        if (row < im.at + im.n) {
            const int64_t k = row - im.at;
            thw[0] = (int32_t) (p - k);
            thw[1] = (int32_t) (p - k + k / im.nx);
            thw[2] = (int32_t) (p - k + k % im.nx);
            return;
        }
        p -= im.n - span;
    }
    thw[0] = thw[1] = thw[2] = (int32_t) p;
}

int64_t Qwen4::turn(int64_t row) const {
    int32_t thw[3];
    turn_of(row, thw);
    return thw[0];
}

const int32_t* Qwen4::turns(int64_t pos, int n, int64_t* first) {
    int32_t thw[3];
    turn_of(pos, thw);
    *first = thw[0];
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return nullptr;
    if (axes_pos_ != pos || axes_n_ != n || axes_set_ != images_set_) {
        for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + (size_t) t * 3);
        ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
        ck(cudaMemcpy(axes_, h_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
           "rotary positions");
        axes_pos_ = pos;
        axes_n_ = n;
        axes_set_ = images_set_;
    }
    return axes_;
}

const int32_t* Qwen4::block_turns(int64_t pos, int n, int idx_block) {
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos - (idx_block - 1);
    });
    if (!pictures) return nullptr;
    for (int t = 0; t < n; ++t) {
        const int64_t p = pos + t;
        const int64_t first_p = std::max<int64_t>(0, p - (idx_block - 1));
        turn_of(first_p, h_blk_axes_.data() + (size_t) t * 3);
    }
    ck(cudaStreamSynchronize(cs(st_)), "block rotary positions");
    ck(cudaMemcpy(blk_axes_, h_blk_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
       "block rotary positions");
    return blk_axes_;
}

// ---- QSA / Full Attention & KV Cache ----

void Qwen4::idx_store_pool(Block& B, int64_t pos, int n) {
    if (B.idx_block <= 0) return;
    int64_t first;
    turns(pos, n, &first);
    const int32_t* baxes = recording_ ? nullptr : block_turns(pos, n, B.idx_block);
    const long long* at = recording_ ? at_ : nullptr;
    q4_idx_store_pool(idx_kraw_, fp(B.idx_k_norm), B.idx_raw_ring, B.idx_pool,
                      idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_,
                      pos, first, n, rms_eps_, st_, at, baxes);
}

void Qwen4::attn_store(Block& B, int64_t pos, int n, bool kv_proj_done, bool k_rope_done) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    if (!kv_proj_done) {
        const Dev* ws[2] = {&B.wk, &B.wv};
        float* ys[2] = {kraw_, v_};
        if (!lin_mixed(ws, ys, 2, n)) lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, q8_xq());
    }
    if (!k_rope_done) {
        head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                       nullptr, axes, sections_, at ? at + 1 : nullptr);
    }
    if (basinkv_on()) {
        if (recording_ && !direct_) {
            if (n != 1) throw std::logic_error("BasinKV graph capture supports single-token decode only");
            basinkv_->append_decode_token_graph_seq_f32(bound_, B.basin_layer, k_, v_, at, st_);
        } else if (n == 1) {
            basinkv_->append_decode_token_seq_f32(bound_, B.basin_layer, k_, v_, (int32_t) pos, st_);
        } else {
            basinkv_->append_prefill_chunk_seq_f32(bound_, B.basin_layer, k_, v_, (int32_t) pos, n, st_);
        }
        return;
    }
    if (kv_ring() > 0) {
        store_ring(B, pos, n, k_, v_);
        return;
    }
    const int kv_stride = n_kv_ * head_dim_;
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const int nb = kv_stride / 32;
        if (at) {
            store_q4_at(k_, B.k_q4, kv_stride, at, n, 0, st_);
            store_q4_at(v_, B.v_q4, kv_stride, at, n, 0, st_);
            dequant_q4_to_q8(B.k_q4, B.k_codes, B.k_scales, kv_stride, n, st_, at);
            dequant_q4_to_q8(B.v_q4, B.v_codes, B.v_scales, kv_stride, n, st_, at);
        } else {
            store_q4(k_, B.k_q4, kv_stride, pos, n, st_);
            store_q4(v_, B.v_q4, kv_stride, pos, n, st_);
            dequant_q4_to_q8(B.k_q4 + (size_t) pos * nb, B.k_codes + (size_t) pos * kv_stride,
                             B.k_scales + (size_t) pos * nb, kv_stride, n, st_);
            dequant_q4_to_q8(B.v_q4 + (size_t) pos * nb, B.v_codes + (size_t) pos * kv_stride,
                             B.v_scales + (size_t) pos * nb, kv_stride, n, st_);
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
#if defined(STRATA_GPU_METAL)
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), q4_metal_parallel_waves_enabled());
#endif
        if (at) {
            store_q8_at(k_, B.k_codes, B.k_scales, kv_stride, at, n, 0, st_, kv_rs_);
            store_q8_at(v_, B.v_codes, B.v_scales, kv_stride, at, n, 0, st_, kv_rs_);
        } else {
            store_q8(k_, B.k_codes, B.k_scales, kv_stride, pos, n, st_, kv_rs_);
            store_q8(v_, B.v_codes, B.v_scales, kv_stride, pos, n, st_, kv_rs_);
        }
    } else if (at) {
#if defined(STRATA_GPU_METAL)
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), q4_metal_parallel_waves_enabled());
#endif
        store_f16_at(k_, B.keys, kv_stride, at, n, 0, st_);
        store_f16_at(v_, B.vals, kv_stride, at, n, 0, st_);
    } else {
#if defined(STRATA_GPU_METAL)
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), q4_metal_parallel_waves_enabled());
#endif
        store_f16(k_, B.keys, kv_stride, pos, n, st_);
        store_f16(v_, B.vals, kv_stride, pos, n, st_);
    }
}

void Qwen4::store_ring(Block& B, int64_t pos, int n, const float* ks, const float* vs) {
    const int ring = kv_ring();
    const int kv_stride = n_kv_ * head_dim_;
    if (pos < prefetched_m_) prefetched_il_ = -1;
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const int nb = kv_stride / 32;
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min({ring, n - s0, q4_stage_srows_});
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            store_q4(kf, q4_stage_k_, kv_stride, 0, step, st_);
            store_q4(vf, q4_stage_v_, kv_stride, 0, step, st_);
            if (p0 + step <= ring) {
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, step, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, step, st_);
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, n1, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, n1, st_);
                dequant_q4_to_q8(q4_stage_k_ + (size_t) n1 * nb, B.k_codes, B.k_scales, kv_stride, n2, st_);
                dequant_q4_to_q8(q4_stage_v_ + (size_t) n1 * nb, B.v_codes, B.v_scales, kv_stride, n2, st_);
            }
            if (B.h_k_q4) {
                ck(cudaMemcpyAsync((uint8_t*) B.h_k_q4 + (size_t) r0 * q4_row, (const uint8_t*) q4_stage_k_,
                                   (size_t) step * q4_row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_q4");
                ck(cudaMemcpyAsync((uint8_t*) B.h_v_q4 + (size_t) r0 * q4_row, (const uint8_t*) q4_stage_v_,
                                   (size_t) step * q4_row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_q4");
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                store_q8(kf, B.k_codes, B.k_scales, kv_stride, p0, step, st_);
                store_q8(vf, B.v_codes, B.v_scales, kv_stride, p0, step, st_);
                if (B.h_k_codes) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.k_codes + (size_t) p0 * crow, (size_t) step * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.k_scales + (size_t) p0 * srow, (size_t) step * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.v_codes + (size_t) p0 * crow, (size_t) step * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.v_scales + (size_t) p0 * srow, (size_t) step * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales");
                }
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                store_q8(kf, B.k_codes, B.k_scales, kv_stride, p0, n1, st_);
                store_q8(vf, B.v_codes, B.v_scales, kv_stride, p0, n1, st_);
                store_q8(kf + (size_t) n1 * kv_stride, B.k_codes, B.k_scales, kv_stride, 0, n2, st_);
                store_q8(vf + (size_t) n1 * kv_stride, B.v_codes, B.v_scales, kv_stride, 0, n2, st_);
                if (B.h_k_codes) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.k_codes + (size_t) p0 * crow, (size_t) n1 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) (r0 + n1) * crow,
                                       (const uint8_t*) B.k_codes, (size_t) n2 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.k_scales + (size_t) p0 * srow, (size_t) n1 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) (r0 + n1) * srow,
                                       (const uint8_t*) B.k_scales, (size_t) n2 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.v_codes + (size_t) p0 * crow, (size_t) n1 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) (r0 + n1) * crow,
                                       (const uint8_t*) B.v_codes, (size_t) n2 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.v_scales + (size_t) p0 * srow, (size_t) n1 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) (r0 + n1) * srow,
                                       (const uint8_t*) B.v_scales, (size_t) n2 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales 2");
                }
            }
        }
    } else {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                store_f16(kf, B.keys, kv_stride, p0, step, st_);
                store_f16(vf, B.vals, kv_stride, p0, step, st_);
                if (B.h_keys) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                                       (const uint8_t*) B.keys + (size_t) p0 * row, (size_t) step * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                                       (const uint8_t*) B.vals + (size_t) p0 * row, (size_t) step * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals");
                }
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                store_f16(kf, B.keys, kv_stride, p0, n1, st_);
                store_f16(vf, B.vals, kv_stride, p0, n1, st_);
                store_f16(kf + (size_t) n1 * kv_stride, B.keys, kv_stride, 0, n2, st_);
                store_f16(vf + (size_t) n1 * kv_stride, B.vals, kv_stride, 0, n2, st_);
                if (B.h_keys) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                                       (const uint8_t*) B.keys + (size_t) p0 * row, (size_t) n1 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) (r0 + n1) * row,
                                       (const uint8_t*) B.keys, (size_t) n2 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                                       (const uint8_t*) B.vals + (size_t) p0 * row, (size_t) n1 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) (r0 + n1) * row,
                                       (const uint8_t*) B.vals, (size_t) n2 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals 2");
                }
            }
        }
    }
    if (kv_store_ev_) ck(cudaEventRecord((cudaEvent_t) kv_store_ev_, cs(st_)), "kv_store_ev");
}

void Qwen4::start_kv_stage_dma(const Block& B, int buf, int64_t row0, int m, bool wait_store) {
    if (m <= 0) return;
    if (wait_store && kv_store_ev_) ck(cudaStreamWaitEvent(cs(kv_stream_), (cudaEvent_t) kv_store_ev_, 0), "wait kv store");
    ck(cudaStreamWaitEvent(cs(kv_stream_), (cudaEvent_t) kv_use_ev_[buf], 0), "wait kv stage free");
    KvStage& S = kv_stage_[buf];
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        ck(cudaMemcpyAsync(S.k_q4, (const uint8_t*) B.h_k_q4 + (size_t) row0 * q4_row, (size_t) m * q4_row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_q4");
        ck(cudaMemcpyAsync(S.v_q4, (const uint8_t*) B.h_v_q4 + (size_t) row0 * q4_row, (size_t) m * q4_row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_q4");
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        ck(cudaMemcpyAsync(S.k_codes, (const uint8_t*) B.h_k_codes + (size_t) row0 * crow, (size_t) m * crow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_codes");
        ck(cudaMemcpyAsync(S.k_scales, (const uint8_t*) B.h_k_scales + (size_t) row0 * srow, (size_t) m * srow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_scales");
        ck(cudaMemcpyAsync(S.v_codes, (const uint8_t*) B.h_v_codes + (size_t) row0 * crow, (size_t) m * crow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_codes");
        ck(cudaMemcpyAsync(S.v_scales, (const uint8_t*) B.h_v_scales + (size_t) row0 * srow, (size_t) m * srow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_scales");
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        ck(cudaMemcpyAsync(S.keys, (const uint8_t*) B.h_keys + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage keys");
        ck(cudaMemcpyAsync(S.vals, (const uint8_t*) B.h_vals + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage vals");
    }
    ck(cudaEventRecord((cudaEvent_t) kv_ev_[buf], cs(kv_stream_)), "kv stage ready");
}

void Qwen4::prefetch_layer(int il, int n) {
    const int ring = kv_ring();
    if (ring <= 0 || rows_of_ || recording_ || shared_ahead_) return;
    const Block& B = blocks_[(size_t) il];
    if (!B.gdn || B.next_attn < 0 || pos_ + n <= ring) return;
    // Only prefetch linear cold chunks when the target attention layer will take the dense path.
    const Block& NB = blocks_[(size_t) B.next_attn];
    if (NB.idx_block > 0 && pos_ + n > qsa_dense_limit(NB.idx_block)) return;
    const int64_t cold = pos_ + n - ring;
    const int m0 = (int) std::min<int64_t>(cold, kv_stage_rows());
    if (prefetched_il_ == B.next_attn && prefetched_m_ == m0) return;
    if (m0 <= pos_) {
        start_kv_stage_dma(NB, 0, 0, m0, false);
        prefetched_il_ = B.next_attn;
        prefetched_m_ = m0;
    }
}

void Qwen4::attn_piece(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                       bool whole, float* out, float* ml_out, bool fd) {
    const bool q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (n >= kStageRows) {
        uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q, kc, vc, pos, n, score_, score_floats_, awork_, out, head_dim_, n_head_, n_kv_,
                     attn_scale_, st_, 0, 0, whole, kq8, vq8, kw, vw, q8 ? work_halves_ : 0, nullptr, ml_out);
        return;
    }
    if (!(fd && (q8 ? fdec_q8(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                              score_floats_, st_, whole, ml_out)
                    : fdec_f16(q, kc, vc, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                               score_floats_, st_, whole, ml_out))))
        attend(q, kc, vc, pos, n, score_, chunk_, out, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, whole,
               nullptr, 0, score_floats_, kq8, vq8, nullptr, score_floats_, ml_out);
}

void Qwen4::attn_stream_dense(Block& B, int il, int64_t pos, int n, const float* q, float* out) {
    const int ring = kv_ring();
    const bool q8 = codes_read();
    const bool fd = fdec_ && pos >= fdec_from_;
    if (pos + n <= ring) {
        const Kvq8 kq8{B.k_codes, B.k_scales}, vq8{B.v_codes, B.v_scales};
        if (n >= kStageRows) {
            uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
            uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
            if (!(fattn_ && (q8 ? fattn_q8(q, kq8, vq8, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                           score_floats_, st_)
                                : fattn_f16(q, B.keys, B.vals, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                            score_, score_floats_, st_))))
                attend_batch(blas_, q, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, score_floats_,
                             awork_, out, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                             q8 ? kq8 : Kvq8{}, q8 ? vq8 : Kvq8{}, kw, vw, q8 ? work_halves_ : 0);
        } else if (!(fd && (q8 ? fdec_q8(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                         score_, score_floats_, st_)
                               : fdec_f16(q, B.keys, B.vals, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_,
                                          attn_scale_, score_, score_floats_, st_)))) {
            attend(q, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, chunk_, out, head_dim_, n_head_,
                   n_kv_, attn_scale_, st_, 0, 0, false, nullptr, 0, score_floats_,
                   q8 ? kq8 : Kvq8{}, q8 ? vq8 : Kvq8{});
        }
        return;
    }

    const int64_t total = pos + n;
    const int64_t cold = total - ring;
    const int stage_rows = kv_stage_rows();
    const size_t kv_stride = (size_t) n_kv_ * head_dim_;
    const size_t s_stride = kv_stride / 32;
    const size_t hq = (size_t) n_head_ * head_dim_;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;

    const auto eval_piece = [&](const uint16_t* kc, const uint16_t* vc, Kvq8 kp, Kvq8 vp, int64_t r0, int m,
                                bool first_piece) {
        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
            attn_piece(q_sub, kc, vc, kp, vp, (pos + t0) - r0, n_causal, false, dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                 n_causal, n_head_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
            attn_piece(q_sub, kc, vc, kp, vp, (int64_t) m - n_full, n_full, true, dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                 n_full, n_head_, head_dim_, st_);
        }
    };

    const int m0 = (int) std::min<int64_t>(cold, stage_rows);
    const bool have_prefetch = prefetched_il_ == il && prefetched_m_ == m0 && m0 <= pos && !shared_ahead_;
    prefetched_il_ = -1;
    if (!have_prefetch) start_kv_stage_dma(B, 0, 0, m0, m0 > pos || shared_ahead_);
    for (int64_t c0 = 0, step = 0, step_idx = 0; c0 < cold; c0 += step, ++step_idx) {
        const int buf = (int) (step_idx & 1);
        step = std::min<int64_t>(cold - c0, stage_rows);
        if (c0 + step < cold) {
            const int64_t next_c0 = c0 + step;
            const int next_m = (int) std::min<int64_t>(cold - next_c0, stage_rows);
            start_kv_stage_dma(B, buf ^ 1, next_c0, next_m, next_c0 + next_m > pos || shared_ahead_);
        }
        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) kv_ev_[buf], 0), "wait kv stage");
        const KvStage& S = kv_stage_[buf];
        if (opt_.kv_format == KvFmt::kQ4_0) {
            dequant_q4_to_q8(S.k_q4, S.k_codes, S.k_scales, (int) kv_stride, (int) step, st_);
            dequant_q4_to_q8(S.v_q4, S.v_codes, S.v_scales, (int) kv_stride, (int) step, st_);
        }
        eval_piece(q8 ? nullptr : S.keys, q8 ? nullptr : S.vals, q8 ? Kvq8{S.k_codes, S.k_scales} : Kvq8{},
                   q8 ? Kvq8{S.v_codes, S.v_scales} : Kvq8{}, c0, (int) step, c0 == 0);
        ck(cudaEventRecord((cudaEvent_t) kv_use_ev_[buf], cs(st_)), "kv stage used");
    }

    const int p0 = (int) (cold % ring);
    const int m1 = ring - p0;
    const int m2 = p0;
    eval_piece(q8 ? nullptr : B.keys + (size_t) p0 * kv_stride, q8 ? nullptr : B.vals + (size_t) p0 * kv_stride,
               q8 ? Kvq8{B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * s_stride} : Kvq8{},
               q8 ? Kvq8{B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * s_stride} : Kvq8{},
               cold, m1, false);
    if (m2 > 0)
        eval_piece(q8 ? nullptr : B.keys, q8 ? nullptr : B.vals,
                   q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{}, q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{},
                   cold + m1, m2, false);
}

// --kv-resident + QSA sparse: gather only the <= 2051 selected rows per token from pinned host RAM into kv_stage_[0].
void Qwen4::attn_stream_qsa(Block& B, int, int64_t pos, int n, const float* q, float* out,
                            const float* idx_q, const float* idx_pool) {
    const int ring = kv_ring();
    const bool q8 = codes_read();
    const int top_blocks = qsa_top_blocks(B.idx_block);
    const int max_blocks = (int) ((pos + n) / B.idx_block);
    const int q_chunk = std::max(1, std::min(n, (int) (score_floats_ / std::max(1, max_blocks))));
    const size_t kv_stride = (size_t) n_kv_ * head_dim_;
    const size_t hq = (size_t) n_head_ * head_dim_;
    const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    const size_t crow = kv_stride;
    const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t f16_row = kv_stride * sizeof(uint16_t);
    const float* iq_base = idx_q ? idx_q : idx_q_;
    const float* pool_base = idx_pool ? idx_pool : B.idx_pool;

    for (int off = 0; off < n; off += q_chunk) {
        const int m = std::min(q_chunk, n - off);
        q4_qsa_score(iq_base + (size_t) off * (size_t) idx_heads_ * (size_t) idx_dim_, pool_base,
                     score_, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
        q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                    top_blocks, B.idx_block, pos + off, m, st_, nullptr);
        // If all rows of this sub-batch still fit in VRAM ring without wrapping, attend directly from VRAM.
        if (pos + off + m <= ring) {
            q4_qsa_attend(q + (size_t) off * hq, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals,
                          q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{}, q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{},
                          qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_, out + (size_t) off * hq,
                          score_, score_floats_, head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_);
            continue;
        }
        ck(cudaMemcpyAsync(h_sel_ids_, qsa_sel_ids_, (size_t) m * (size_t) qsa_sel_cap_ * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)), "qsa sel_ids d2h");
        ck(cudaMemcpyAsync(h_sel_count_, qsa_sel_count_, (size_t) m * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)), "qsa sel_count d2h");
        ck(cudaStreamSynchronize(cs(st_)), "qsa stream gather sync");
        KvStage& S = kv_stage_[0];
        for (int t = 0; t < m; ++t) {
            const int cnt = h_sel_count_[t];
            const int32_t* ids = h_sel_ids_ + (size_t) t * (size_t) qsa_sel_cap_;
            if (opt_.kv_format == KvFmt::kQ4_0) {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * q4_row, (const uint8_t*) B.h_k_q4 + c * q4_row, q4_row);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * q4_row, (const uint8_t*) B.h_v_q4 + c * q4_row, q4_row);
                }
                ck(cudaMemcpyAsync(S.k_q4, h_qsa_k_, (size_t) cnt * q4_row, cudaMemcpyHostToDevice, cs(st_)), "qsa k_q4");
                ck(cudaMemcpyAsync(S.v_q4, h_qsa_v_, (size_t) cnt * q4_row, cudaMemcpyHostToDevice, cs(st_)), "qsa v_q4");
                dequant_q4_to_q8(S.k_q4, S.k_codes, S.k_scales, (int) kv_stride, cnt, st_);
                dequant_q4_to_q8(S.v_q4, S.v_codes, S.v_scales, (int) kv_stride, cnt, st_);
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * crow, (const uint8_t*) B.h_k_codes + c * crow, crow);
                    std::memcpy((uint8_t*) h_qsa_ks_ + (size_t) j * srow, (const uint8_t*) B.h_k_scales + c * srow, srow);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * crow, (const uint8_t*) B.h_v_codes + c * crow, crow);
                    std::memcpy((uint8_t*) h_qsa_vs_ + (size_t) j * srow, (const uint8_t*) B.h_v_scales + c * srow, srow);
                }
                ck(cudaMemcpyAsync(S.k_codes, h_qsa_k_, (size_t) cnt * crow, cudaMemcpyHostToDevice, cs(st_)), "qsa kc");
                ck(cudaMemcpyAsync(S.k_scales, h_qsa_ks_, (size_t) cnt * srow, cudaMemcpyHostToDevice, cs(st_)), "qsa ks");
                ck(cudaMemcpyAsync(S.v_codes, h_qsa_v_, (size_t) cnt * crow, cudaMemcpyHostToDevice, cs(st_)), "qsa vc");
                ck(cudaMemcpyAsync(S.v_scales, h_qsa_vs_, (size_t) cnt * srow, cudaMemcpyHostToDevice, cs(st_)), "qsa vs");
            } else {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * f16_row, (const uint8_t*) B.h_keys + c * f16_row, f16_row);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * f16_row, (const uint8_t*) B.h_vals + c * f16_row, f16_row);
                }
                ck(cudaMemcpyAsync(S.keys, h_qsa_k_, (size_t) cnt * f16_row, cudaMemcpyHostToDevice, cs(st_)), "qsa k16");
                ck(cudaMemcpyAsync(S.vals, h_qsa_v_, (size_t) cnt * f16_row, cudaMemcpyHostToDevice, cs(st_)), "qsa v16");
            }
            // Attend over contiguous rows [0..cnt) using dense attend() for this 1 token!
            attend(q + (size_t) (off + t) * hq, q8 ? nullptr : S.keys, q8 ? nullptr : S.vals, cnt - 1, 1,
                   score_, 1, out + (size_t) (off + t) * hq, head_dim_, n_head_, n_kv_, attn_scale_, st_,
                   0, 0, false, nullptr, 0, score_floats_,
                   q8 ? Kvq8{S.k_codes, S.k_scales} : Kvq8{}, q8 ? Kvq8{S.v_codes, S.v_scales} : Kvq8{});
            ck(cudaStreamSynchronize(cs(st_)), "qsa token sync");
        }
    }
}

void Qwen4::attn_run_stream(Block& B, int il, int64_t pos, int n) {
    if (recording_) throw std::logic_error("a streamed attention layer is not recorded");
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    if (B.idx_block > 0) {
        lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
        idx_store_pool(B, pos, n);
    }
    lin(B.wq, xn_, qg_, n, q8_xq());
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, nullptr);
    attn_store(B, pos, n);
    if (B.idx_block > 0 && pos + n > qsa_dense_limit(B.idx_block)) {
        head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                       first, n, rms_eps_, st_, nullptr, axes, sections_, nullptr);
        attn_stream_qsa(B, il, pos, n, q_, att_);
    } else {
        attn_stream_dense(B, il, pos, n, q_, att_);
    }
    const bool q_wo =
#if defined(STRATA_GPU_METAL)
        opt_.metal_optimize &&
#endif
        B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
        !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
        ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

int Qwen4::head_key(int il, int n) const {
    if (blocks_[(size_t) il].gdn) return 0;
    if (basinkv_on() && basinkv_) {
        return pos_ < basinkv_->resident_tokens() ? room_key(n) : 30;
    }
    return room_key(n);
}

void Qwen4::on_keep_truncate(int64_t new_pos, int, int) {
    if (!basinkv_) return;
    for (int il = 0; il < n_layer_; ++il) {
        if (runs(il) && blocks_[(size_t) il].basin_layer >= 0)
            basinkv_->truncate_layer_seq(bound_, blocks_[(size_t) il].basin_layer, (int32_t) new_pos, st_);
    }
}

void Qwen4::on_after_keep(int64_t new_pos) {
    if (!basinkv_) return;
    if (basinkv_->is_paged() && !metal_bell_in_pass()) {
        const int32_t s = bound_;
        basinkv_->ensure_decode_headroom(&s, 1, 1, st_, /*allow_sync=*/true);
    }
    if (!draft_ || (int) blocks_.size() <= n_layer_) return;
    const int bl = blocks_[(size_t) n_layer_].basin_layer;
    if (bl >= 0) basinkv_->truncate_layer_seq(bound_, bl, (int32_t) new_pos, st_);
}

bool Qwen4::can_record(int n) const {
    if (!basinkv_on()) return true;
    // --basinkv-qsa scores blocks with the resident indexer right after each append, which cannot be captured
    // inside a graph on the background stream: run eager / direct bell instead.
    return n == 1 && !basinkv_qsa_on() && basinkv_ && basinkv_->is_using_uva();
}

bool Qwen4::can_direct_bell(int n) const {
    if (kv_ring() > 0) return false;
    if (!in_step_ && !images_.empty()) {
        int max_idx_block = 0;
        if (!basinkv_on()) {
            for (int il = lo_; il < hi_; ++il)
                max_idx_block = std::max(max_idx_block, blocks_[(size_t) il].idx_block);
        }
        const int64_t lookback = max_idx_block > 0 ? (int64_t) (max_idx_block - 1) : 0;
        const bool hits_image = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
            return im.at < pos_ + n && im.at + im.n > pos_ - lookback;
        });
        if (hits_image) return false;
    }
    if (!basinkv_on()) return true;
    if (!basinkv_ || !basinkv_->is_using_uva()) return false;
    // In single-sequence Engine::run() (!in_step_), only n == 1 and speculative window / keep replay
    // (n < kStageRows && (windowed_ || in_keep_replay_)) take the zero-sync append_decode_token path in
    // attn_basinkv(); multi-token prompt tails outside window/replay fall into append_prefill_chunk /
    // attn_basinkv_exact, which may call stream_synchronize() and deadlock inside an active Metal doorbell pass.
    if (!in_step_ && n > 1 && !(n < kStageRows && (windowed_ || in_keep_replay_))) return false;
    return true;
}

void Qwen4::on_before_direct_bell(const int* seqs, int n, int tokens_per_seq) {
    if (!basinkv_) return;
    basinkv_->join_all_pending(st_);
    basinkv_->sync_host_state(st_);
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        const int64_t s_pos = (s == bound_) ? pos_ : seqs_[(size_t) s].pos;
        for (int il = lo_; il < hi_; ++il) {
            const int bl = blocks_[(size_t) il].basin_layer;
            if (bl >= 0 && basinkv_->seq_len_seq(s, bl) > (int32_t) s_pos)
                basinkv_->truncate_layer_seq(s, bl, (int32_t) s_pos, st_);
        }
    }
    call_basinkv_ensure_decode_headroom(*basinkv_, seqs, n, std::max(1, tokens_per_seq), st_);
}

void Qwen4::on_before_capture() {
    if (!basinkv_) return;
    basinkv_->join_all_pending(st_);
    if (basinkv_->is_paged()) {
        const int32_t s = bound_;
        basinkv_->ensure_decode_headroom(&s, 1, 1, st_, /*allow_sync=*/true);
    }
}

void Qwen4::on_end_capture() {
    if (basinkv_) basinkv_->join_bg_in_capture(st_);
}

void Qwen4::on_graph_launch() {
    if (!basinkv_) return;
    basinkv_->join_all_pending(st_);
    const bool allow_sync = (metal_bell_active_slots_ == 0);
    if (step_launch_seqs_ && step_launch_n_ > 0) {
        if (basinkv_->is_paged())
            basinkv_->ensure_decode_headroom(step_launch_seqs_, step_launch_n_, 1, st_, allow_sync);
        for (int i = 0; i < step_launch_n_; ++i) basinkv_->mark_seq_dirty(step_launch_seqs_[i]);
    } else {
        if (basinkv_->is_paged()) {
            const int32_t s = bound_;
            basinkv_->ensure_decode_headroom(&s, 1, 1, st_, allow_sync);
        }
        basinkv_->mark_seq_dirty(bound_);
    }
}

// --basinkv-qsa: score every complete index block of the history with the model's own QSA indexer and hand the
// reduction onto BasinKV's 16-token blocks straight to its selector (into this layer's private score plane so
// background selection across layers never aliases).
void Qwen4::basin_qsa_select(Block& B, int64_t pos, int n, const int32_t* axes, int cap, bool last_row_at_zero) {
    if (!basinkv_qsa_on() || !basinkv_ || B.basin_layer < 0 || B.idx_block <= 0 || !basin_qsa_buf_ || !B.idx_pool) return;
    const int blk_sz = basinkv_->config().block_size;
    if (B.idx_block > blk_sz || (blk_sz % B.idx_block) != 0) return;
    float* dst = basinkv_->external_scores_buffer_seq(bound_, B.basin_layer);
    if (!dst) return;
    const int ratio = blk_sz / B.idx_block;
    const int nb4 = (int) ((pos + n) / B.idx_block);
    const int nb16 = nb4 / ratio;
    const int eff_cap = cap >= 0 ? cap : opt_.basinkv_cap;
    if (nb16 <= 0 || pos + n <= basinkv_->resident_tokens()) {
        // Short context (all blocks linearly resident): skip QSA scoring, still advance BasinKV step counter.
        basinkv_->submit_select_from_scores_seq(bound_, B.basin_layer, dst, st_, eff_cap);
        return;
    }
    const size_t iq = (size_t) idx_heads_ * (size_t) idx_dim_;
    const float* qraw_last = last_row_at_zero ? idx_qraw_ : (idx_qraw_ + (size_t) (n - 1) * iq);
    int32_t thw[3];
    turn_of(pos + n - 1, thw);
    const int32_t* axes_last = axes ? (axes + (size_t) (n - 1) * 3) : nullptr;
    head_norm_rope(qraw_last, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                   thw[0], 1, rms_eps_, st_, nullptr, axes_last, sections_, nullptr);
    // Wait for any previous background select on THIS (seq, layer) before writing its private score buffer on st_.
    basinkv_->wait_layer_ready_seq(bound_, B.basin_layer, st_);
    // One row: the last token of this step decides what the next step's working set must hold.
    q4_qsa_score(idx_q_, B.idx_pool, basin_qsa_buf_, nb4, nb4, idx_heads_, idx_dim_, B.idx_block,
                 pos + n - 1, 1, st_, nullptr);
    // Fill the whole [n_kv, max_blocks] plane: blocks past nb4 (an incomplete tail, and anything the pool never
    // reaches) come out -inf, which makes the selector leave them where they are.
    basinkv_qsa_reduce_blocks(basin_qsa_buf_, nb4, dst, basin_bscore_blocks_, basin_bscore_blocks_,
                              ratio, n_kv_, st_);
    basinkv_->submit_select_from_scores_seq(bound_, B.basin_layer, dst, st_, eff_cap);
}

void Qwen4::basin_qsa_select_seq(Block& B, int seq, int64_t pos, int m, int row_off, const long long* at_last,
                                 int cap) {
    if (!basinkv_qsa_on() || !basinkv_ || B.basin_layer < 0 || B.idx_block <= 0 || !basin_qsa_buf_ || !B.idx_pool) return;
    const int blk_sz = basinkv_->config().block_size;
    if (B.idx_block > blk_sz || (blk_sz % B.idx_block) != 0) return;
    float* dst = basinkv_->external_scores_buffer_seq(seq, B.basin_layer);
    if (!dst) return;
    const int ratio = blk_sz / B.idx_block;
    const int nb4 = (int) ((pos + m) / B.idx_block);
    const int nb16 = nb4 / ratio;
    const int eff_cap = cap >= 0 ? cap : opt_.basinkv_cap;
    if (nb16 <= 0 || pos + m <= basinkv_->resident_tokens()) {
        // Short context (all blocks linearly resident): skip QSA scoring, still advance BasinKV step counter.
        basinkv_->submit_select_from_scores_seq(seq, B.basin_layer, dst, st_, eff_cap);
        return;
    }
    const size_t iq = (size_t) idx_heads_ * (size_t) idx_dim_;
    const float* qraw_last = idx_qraw_ + (size_t) (row_off + m - 1) * iq;
    const float* seq_pool = (const float*) seq_buf(seq, B.idx_pool);
    // Normalize + IMRoPE ONLY the last row of this sequence group using device-side turn at_last + 1 (zero host sync,
    // keeping Direct Chunked Metal Doorbell fully async).
    head_norm_rope(qraw_last, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                   0, 1, rms_eps_, st_, nullptr, nullptr, sections_, at_last + 1);
    basinkv_->wait_layer_ready_seq(seq, B.basin_layer, st_);
    q4_qsa_score(idx_q_, seq_pool, basin_qsa_buf_, nb4, nb4, idx_heads_, idx_dim_, B.idx_block,
                 pos + m - 1, 1, st_, nullptr);
    basinkv_qsa_reduce_blocks(basin_qsa_buf_, nb4, dst, basin_bscore_blocks_, basin_bscore_blocks_,
                              ratio, n_kv_, st_);
    basinkv_->submit_select_from_scores_seq(seq, B.basin_layer, dst, st_, eff_cap);
}

void Qwen4::attn_basinkv_exact(Block& B, int64_t pos, int n, const float* q, float* out) {
    const int64_t total = pos + n;
    const size_t hq = (size_t) n_head_ * head_dim_;
    const bool fd = fdec_ && pos >= fdec_from_;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;
    const Kvq8 empty_q8{};

    for (int64_t r0 = 0; r0 < total; r0 += basin_stage_rows_) {
        const int m = (int) std::min<int64_t>(total - r0, basin_stage_rows_);
        const bool first_piece = (r0 == 0);
        basinkv_->materialize_range_seq_f16(bound_, B.basin_layer, (int32_t) r0, m, basin_stage_k_, basin_stage_v_, st_);

        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, (pos + t0) - r0, n_causal, false,
                       dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                 n_causal, n_head_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, (int64_t) m - n_full, n_full, true,
                       dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                 n_full, n_head_, head_dim_, st_);
        }
    }
}

void Qwen4::attn_basinkv(Block& B, int il, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const bool graph_cap = recording_ && !direct_;
    const long long* at = graph_cap ? at_ : nullptr;
    const int res = basinkv_->resident_tokens();
    // --basinkv-qsa (trunk QSA layers only; blk.40 keeps lightweight Quest/Sphere lookahead): project indexer q/k
    // and pool keys. On Metal, skip idx_q_proj entirely while pos + n <= res and project only row n - 1 when n > 1.
    const bool use_qsa_sel = layer_uses_basinkv_qsa(il) && B.idx_pool != nullptr && basin_qsa_buf_ != nullptr;
    bool kvp_done = false;
    bool qsa_last_at_zero = false;
#if defined(STRATA_GPU_METAL)
    bool idx_k_done = false;
    if (use_qsa_sel && n == 1 && pos + 1 > res) {
        const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
        float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
        if (lin_mixed(ws5, ys5, 5, n)) kvp_done = idx_k_done = true;
    } else if (use_qsa_sel) {
        const Dev* ws4[4] = {&B.wq, &B.wk, &B.wv, &B.idx_k_proj};
        float* ys4[4] = {qg_, kraw_, v_, idx_kraw_};
        if (lin_mixed(ws4, ys4, 4, n)) kvp_done = idx_k_done = true;
    }
    if (!kvp_done) {
        const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
        float* ys3[3] = {qg_, kraw_, v_};
        kvp_done = lin_mixed(ws3, ys3, 3, n);
    }
    if (use_qsa_sel) {
        if (!idx_k_done) {
            if (n == 1) {
                if (pos + 1 > res) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, 1, q8_xq());
                else lin(B.idx_k_proj, xn_, idx_kraw_, 1, q8_xq());
            } else {
                lin(B.idx_k_proj, xn_, idx_kraw_, n, q8_xq());
            }
        }
        if (n > 1 && pos + n > res) {
            lin(B.idx_q_proj, xn_ + (size_t) (n - 1) * (size_t) n_embd_, idx_qraw_, 1, nullptr);
            qsa_last_at_zero = true;
        }
        idx_store_pool(B, pos, n);
    }
    if (!kvp_done) lin(B.wq, xn_, qg_, n, q8_xq());
#else
    if (use_qsa_sel) {
        const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
        float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
        kvp_done = lin_mixed(ws5, ys5, 5, n);
    }
    if (!kvp_done) lin(B.wq, xn_, qg_, n, q8_xq());
    if (use_qsa_sel) {
        if (!kvp_done) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, q8_xq());
        idx_store_pool(B, pos, n);
    }
#endif
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr);

    const bool q8_hot = basinkv_->hot_quant() == BasinHotQuant::kQ8_0;
    const size_t kv_rs = (size_t) n_kv_ * (size_t) head_dim_;
    uint16_t* hk = q8_hot ? nullptr : basinkv_->hot_k_seq(bound_, B.basin_layer);
    uint16_t* hv = q8_hot ? nullptr : basinkv_->hot_v_seq(bound_, B.basin_layer);
    const Kvq8 kq8 = q8_hot ? Kvq8{basinkv_->hot_k_q8_seq(bound_, B.basin_layer),
                                   basinkv_->hot_k_scale_seq(bound_, B.basin_layer), kv_rs}
                            : Kvq8{};
    const Kvq8 vq8 = q8_hot ? Kvq8{basinkv_->hot_v_q8_seq(bound_, B.basin_layer),
                                   basinkv_->hot_v_scale_seq(bound_, B.basin_layer), kv_rs}
                            : Kvq8{};

    if (graph_cap) {
        if (n != 1) throw std::logic_error("BasinKV graph capture supports single-token decode only");
        attn_store(B, pos, 1, kvp_done);
        const long long* d_epos = basinkv_->d_eff_pos_seq(bound_, B.basin_layer);
        const int eff_room = pos < res ? std::min({room(1), res, opt_.max_context}) : std::min(res, opt_.max_context);
        const int64_t bucket_pos = pos < res ? pos : (int64_t) res - 1;
        if (!(fdec_ && bucket_pos >= fdec_from_ &&
              (q8_hot ? fdec_q8(q_, kq8, vq8, pos, 1, d_epos, eff_room, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                score_, score_floats_, st_)
                      : fdec_f16(q_, hk, hv, pos, 1, d_epos, eff_room, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                 score_, score_floats_, st_))))
            attend(q_, hk, hv, pos, 1, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   d_epos, eff_room, 0, kq8, vq8, nullptr, score_floats_);
        basinkv_->submit_lookahead_graph_seq_f32(bound_, B.basin_layer, q_, st_);
    } else if (n == 1) {
        attn_store(B, pos, 1, kvp_done);
        const int64_t epos = basinkv_->effective_pos(pos);
        if (!(fdec_ && epos >= fdec_from_ &&
              (q8_hot ? fdec_q8(q_, kq8, vq8, epos, 1, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                score_, score_floats_, st_)
                      : fdec_f16(q_, hk, hv, epos, 1, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                 score_floats_, st_))))
            attend(q_, hk, hv, epos, 1, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   nullptr, 0, 0, kq8, vq8, nullptr, score_floats_);
        if (use_qsa_sel) basin_qsa_select(B, pos, 1, axes, -1, qsa_last_at_zero);
        else basinkv_->submit_lookahead_seq_f32(bound_, B.basin_layer, q_, st_);
    } else if (pos + n <= res && !metal_bell_in_pass()) {
        // Outside an active Metal chunked doorbell pass, append_prefill_chunk_seq_f32() keeps short-context
        // behavior byte-identical. Inside an active pass it could call stream_synchronize() (dirty sync /
        // paged block lease / tail flush) and deadlock against in-flight waits, so fall through to the
        // zero-sync segmented append_decode_token_seq_f32() branch below (Contract S2).
        attn_store(B, pos, n, kvp_done);
        if (n >= kStageRows) {
            uint16_t* kw = q8_hot && q8w_ ? (uint16_t*) q8w_ : nullptr;
            uint16_t* vw = kw ? kw + work_halves_ : nullptr;
            if (!(fattn_ && (q8_hot ? fattn_q8(q_, kq8, vq8, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                               score_, score_floats_, st_)
                                    : fattn_f16(q_, hk, hv, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                                score_, score_floats_, st_))))
                attend_batch(blas_, q_, hk, hv, pos, n, score_, score_floats_, awork_, att_, head_dim_, n_head_, n_kv_,
                             attn_scale_, st_, 0, 0, false, kq8, vq8, kw, vw, kw ? work_halves_ : 0);
        } else if (!(fdec_ && pos >= fdec_from_ &&
                     (q8_hot ? fdec_q8(q_, kq8, vq8, pos, n, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                       score_, score_floats_, st_)
                             : fdec_f16(q_, hk, hv, pos, n, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                        score_, score_floats_, st_)))) {
            attend(q_, hk, hv, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   nullptr, 0, 0, kq8, vq8, nullptr, score_floats_);
        }
    } else if (n < kStageRows && (windowed_ || in_keep_replay_)) {
        // Long-context speculative decoding window / keep replay: compute K/V once, then step by contiguous
        // block segments so every token attends over the zero-hole sparse hot slab with exact causal ordering.
        if (!kvp_done) lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
        head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_,
                       st_, nullptr, axes, sections_, nullptr);
        const int blk_sz = basinkv_->config().block_size;
        const size_t kv_stride = (size_t) n_kv_ * head_dim_;
        const size_t hq_stride = (size_t) n_head_ * head_dim_;
        for (int off = 0; off < n;) {
            const int64_t cur_pos = pos + off;
            const int rem_in_blk = blk_sz - (int) (cur_pos % blk_sz);
            const int seg_n = std::min(n - off, rem_in_blk);
            for (int t = 0; t < seg_n; ++t) {
                const size_t row_off = (size_t) (off + t) * kv_stride;
                basinkv_->append_decode_token_seq_f32(bound_, B.basin_layer, k_ + row_off, v_ + row_off,
                                                      (int32_t) (cur_pos + t), st_);
            }
            const int64_t epos = basinkv_->effective_pos(cur_pos);
            const float* q_seg = q_ + (size_t) off * hq_stride;
            float* out_seg = att_ + (size_t) off * hq_stride;
            if (!(fdec_ && epos >= fdec_from_ &&
                  (q8_hot ? fdec_q8(q_seg, kq8, vq8, epos, seg_n, nullptr, 0, out_seg, head_dim_, n_head_, n_kv_,
                                    attn_scale_, score_, score_floats_, st_)
                          : fdec_f16(q_seg, hk, hv, epos, seg_n, nullptr, 0, out_seg, head_dim_, n_head_, n_kv_,
                                     attn_scale_, score_, score_floats_, st_))))
                attend(q_seg, hk, hv, epos, seg_n, score_, chunk_, out_seg, head_dim_, n_head_, n_kv_, attn_scale_, st_,
                       0, 0, false, nullptr, 0, 0, kq8, vq8, nullptr, score_floats_);
            off += seg_n;
        }
        const float* q_last = q_ + (size_t) (n - 1) * hq_stride;
        if (use_qsa_sel) basin_qsa_select(B, pos, n, axes, -1, qsa_last_at_zero);
        else basinkv_->submit_lookahead_seq_f32(bound_, B.basin_layer, q_last, st_);
    } else {
        // Long-context prefill chunk (including prompt tail 1 < n < kStageRows): exact chunked online softmax
        // over materialized host KV + prime sparse working set with the final prompt query for decode token 0.
        attn_store(B, pos, n, kvp_done);
        attn_basinkv_exact(B, pos, n, q_, att_);
        const float* q_last = q_ + (size_t) (n - 1) * (size_t) n_head_ * (size_t) head_dim_;
        const int prime_cap = std::min(64, basinkv_->config().sparse_blocks);
        if (prime_cap > 0) {
            if (use_qsa_sel) basin_qsa_select(B, pos, n, axes, prime_cap, qsa_last_at_zero);
            else basinkv_->submit_lookahead_seq_f32(bound_, B.basin_layer, q_last, st_, prime_cap);
        }
    }

    const bool q_wo =
#if defined(STRATA_GPU_METAL)
        opt_.metal_optimize &&
#endif
        B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
        !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
        ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

void Qwen4::attn(Block& B, int il, int64_t pos, int n) {
    const void* const attn_xh = std::exchange(gr_attn_xh_, nullptr);
    (void) attn_xh;
    if (rows_of_) return attn_rows(B, il, n);
    if (basinkv_on()) return attn_basinkv(B, il, pos, n);
    if (kv_ring() > 0) return attn_run_stream(B, il, pos, n);

    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    const bool q8 = codes_read();

    const bool use_qsa = B.idx_block > 0 && (at ? (room(n) > idx_top_k_) : (pos + n > qsa_dense_limit(B.idx_block)));
    // Always update QSA indexer raw ring and pooled keys (even while pos+n <= 2051) so later long context has all pools!
#if defined(STRATA_GPU_METAL)
    bool idx_proj_done = false;
    bool qkv_proj_done = false;
    bool k_rope_done = false;
    bool idx_q_rope_done = false;
    const bool par_waves = q4_metal_parallel_waves_enabled() && n < kStageRows && xq_ != nullptr &&
                           B.wq.scale == 1.0f && B.wk.scale == 1.0f && B.wv.scale == 1.0f &&
                           (!B.idx_block || (B.idx_k_proj.scale == 1.0f && (!use_qsa || B.idx_q_proj.scale == 1.0f)));
    if (par_waves) {
        {
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
            if (B.idx_block > 0) {
                if (use_qsa) {
                    const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
                    float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
                    if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
                } else {
                    const Dev* ws4[4] = {&B.wq, &B.wk, &B.wv, &B.idx_k_proj};
                    float* ys4[4] = {qg_, kraw_, v_, idx_kraw_};
                    if (lin_mixed(ws4, ys4, 4, n)) idx_proj_done = qkv_proj_done = true;
                }
            }
            if (!qkv_proj_done) {
                const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
                float* ys3[3] = {qg_, kraw_, v_};
                qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
            }
            if (!qkv_proj_done) {
                lin(B.wq, xn_, qg_, n, xq_);
                lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
                qkv_proj_done = true;
            }
            if (B.idx_block > 0 && !idx_proj_done) {
                if (use_qsa) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, xq_);
                else lin(B.idx_k_proj, xn_, idx_kraw_, n, xq_);
            }
        }
        {
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
            head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n,
                           rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
            head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n,
                           rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
            if (B.idx_block > 0) {
                idx_store_pool(B, pos, n);
                if (use_qsa) {
                    head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_,
                                   theta_scale_, first, n, rms_eps_, st_, nullptr, axes, sections_,
                                   at ? at + 1 : nullptr);
                    idx_q_rope_done = true;
                }
            }
        }
        k_rope_done = true;
    } else {
        if (q4_prefill_f16_ && !half_sum_guard_ && n >= kStageRows && mm_rows_active(n_embd_)) {
            const void* const xh = attn_xh ? attn_xh : prepare_half_x(xn_, n_embd_, n, true);
            if (xh) {
                lin_half(B.wq, xn_, qg_, n, xh);
                lin_half(B.wk, xn_, kraw_, n, xh);
                lin_half(B.wv, xn_, v_, n, xh);
                qkv_proj_done = true;
                if (B.idx_block > 0) {
                    if (use_qsa) lin_half(B.idx_q_proj, xn_, idx_qraw_, n, xh);
                    lin_half(B.idx_k_proj, xn_, idx_kraw_, n, xh);
                    idx_proj_done = true;
                }
            }
        }
        if (!qkv_proj_done && B.idx_block > 0) {
            if (use_qsa) {
                const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
                float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
                if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
            } else {
                const Dev* ws4[4] = {&B.wq, &B.wk, &B.wv, &B.idx_k_proj};
                float* ys4[4] = {qg_, kraw_, v_, idx_kraw_};
                if (lin_mixed(ws4, ys4, 4, n)) idx_proj_done = qkv_proj_done = true;
            }
        }
        if (!qkv_proj_done) {
            const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
            float* ys3[3] = {qg_, kraw_, v_};
            qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
        }
        if (B.idx_block > 0) {
            if (!idx_proj_done) {
                if (use_qsa) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, q8_xq());
                else lin(B.idx_k_proj, xn_, idx_kraw_, n, q8_xq());
            }
            idx_store_pool(B, pos, n);
        }
        if (!qkv_proj_done) lin(B.wq, xn_, qg_, n, q8_xq());
        head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n,
                       rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
    }
    attn_store(B, pos, n, qkv_proj_done, k_rope_done);
#else
    bool idx_proj_done = false;
    bool qkv_proj_done = false;
    const bool idx_q_rope_done = false;
    if (B.idx_block > 0) {
        const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
        float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
        if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
    }
    if (!qkv_proj_done) {
        const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
        float* ys3[3] = {qg_, kraw_, v_};
        qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
    }
    if (B.idx_block > 0) {
        if (!idx_proj_done) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, xq_);
        idx_store_pool(B, pos, n);
    }
    if (!qkv_proj_done) lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
    attn_store(B, pos, n, qkv_proj_done);
#endif

    const Kvq8 kq8 = q8 ? Kvq8{B.k_codes, B.k_scales, kv_rs_} : Kvq8{};
    const Kvq8 vq8 = q8 ? Kvq8{B.v_codes, B.v_scales, kv_rs_} : Kvq8{};
    const uint16_t* kc = q8 ? nullptr : B.keys;
    const uint16_t* vc = q8 ? nullptr : B.vals;

    if (use_qsa) {
        if (!idx_q_rope_done) {
            head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                           first, n, rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
        }
        const int top_blocks = qsa_top_blocks(B.idx_block);
        const int max_blocks = at ? (room(n) / B.idx_block) : (int) ((pos + n) / B.idx_block);
        const size_t hq = (size_t) n_head_ * head_dim_;
        const size_t iq = (size_t) idx_heads_ * idx_dim_;
        const int q_chunk = at ? n : std::max(1, std::min(n, (int) (score_floats_ / std::max(1, max_blocks))));
        for (int off = 0; off < n; off += q_chunk) {
            const int m = std::min(q_chunk, n - off);
            q4_qsa_score(idx_q_ + (size_t) off * iq, B.idx_pool, score_, max_blocks, max_blocks,
                         idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, at);
            q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                        top_blocks, B.idx_block, pos + off, m, st_, at);
            q4_qsa_attend(q_ + (size_t) off * hq, kc, vc, kq8, vq8, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                          att_ + (size_t) off * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                          attn_scale_, 0, st_);
        }
    } else if (n >= kStageRows) {
        uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
        if (!(fattn_ && (q8 ? fattn_q8(q_, kq8, vq8, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                       score_floats_, st_)
                            : fattn_f16(q_, B.keys, B.vals, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                        score_, score_floats_, st_))))
            attend_batch(blas_, q_, kc, vc, pos, n, score_, score_floats_, awork_, att_, head_dim_, n_head_, n_kv_,
                         attn_scale_, st_, 0, 0, false, kq8, vq8, kw, vw, q8 ? work_halves_ : 0);
    } else if (!(fdec_ && pos >= fdec_from_ &&
                 (q8 ? fdec_q8(q_, kq8, vq8, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_,
                               attn_scale_, score_, score_floats_, st_)
                     : fdec_f16(q_, B.keys, B.vals, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_,
                                attn_scale_, score_, score_floats_, st_)))) {
        attend(q_, kc, vc, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_,
               0, 0, false, at, at ? room(n) : 0, 0, kq8, vq8, nullptr, score_floats_);
    }

    const bool q_wo =
#if defined(STRATA_GPU_METAL)
        opt_.metal_optimize &&
#endif
        B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
        !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
        ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

void Qwen4::attn_rows(Block& B, int il, int n) {
    const long long* at = at_;
    const size_t kv = (size_t) n_kv_ * head_dim_, hq = (size_t) n_head_ * head_dim_;

    if (basinkv_on()) {
        const bool graph_cap = recording_ && !direct_;
        const bool q8_hot = basinkv_->hot_quant() == BasinHotQuant::kQ8_0;
        const int res = basinkv_->resident_tokens();
        const int bl = B.basin_layer;
        const bool use_qsa_sel = layer_uses_basinkv_qsa(il) && B.idx_pool != nullptr && basin_qsa_buf_ != nullptr;
        if (use_qsa_sel) {
            bool any_qsa_long = false;
            for (int i = 0, m; i < n; i += m) {
                m = i + 1 < n && rows_of_[i + 1].seq == rows_of_[i].seq ? 2 : 1;
                if (rows_of_[i].pos + m > res) {
                    any_qsa_long = true;
                    break;
                }
            }
            if (any_qsa_long) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, xq_);
            else lin(B.idx_k_proj, xn_, idx_kraw_, n, xq_);
            if (n <= Q4IdxSeqs::kMax) {
                Q4IdxSeqs iseq;
                for (int r = 0; r < n; ++r) {
                    iseq.raw_ring[r] = (float*) seq_buf(rows_of_[r].seq, B.idx_raw_ring);
                    iseq.pool[r] = (float*) seq_buf(rows_of_[r].seq, B.idx_pool);
                }
                q4_idx_store_pool_seqs(idx_kraw_, fp(B.idx_k_norm), iseq, at, idx_dim_, B.idx_block, n_rot_,
                                       theta_scale_, sections_, n, rms_eps_, st_);
#if defined(STRATA_GPU_METAL)
            } else if (n <= 64 && opt_.metal_optimize &&
                       (q4_metal_batch_attn_wide_enabled() || q4_metal_batch_idx_seqs_enabled())) {
                for (int off = 0; off < n; ) {
                    int end = off;
                    while (end < n) {
                        const int m = (end + 1 < n && rows_of_[end + 1].seq == rows_of_[end].seq) ? 2 : 1;
                        if (end - off + m > Q4IdxSeqs::kMax) break;
                        end += m;
                    }
                    if (end == off) end = std::min(n, off + Q4IdxSeqs::kMax);
                    const int cnt = end - off;
                    Q4IdxSeqs iseq;
                    for (int r = 0; r < cnt; ++r) {
                        iseq.raw_ring[r] = (float*) seq_buf(rows_of_[off + r].seq, B.idx_raw_ring);
                        iseq.pool[r] = (float*) seq_buf(rows_of_[off + r].seq, B.idx_pool);
                    }
                    q4_idx_store_pool_seqs(idx_kraw_ + (size_t) off * (size_t) idx_dim_, fp(B.idx_k_norm), iseq,
                                           at + 2 * off, idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, cnt,
                                           rms_eps_, st_);
                    off = end;
                }
#endif
            } else {
                for (int i = 0, m; i < n; i += m) {
                    const Row& r = rows_of_[i];
                    m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
                    q4_idx_store_pool(idx_kraw_ + (size_t) i * idx_dim_, fp(B.idx_k_norm),
                                      (float*) seq_buf(r.seq, B.idx_raw_ring), (float*) seq_buf(r.seq, B.idx_pool),
                                      idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, 0, 0, m, rms_eps_, st_,
                                      at + 2 * i, nullptr);
                }
            }
        }
        {
            const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
            float* ys3[3] = {qg_, kraw_, v_};
            if (!lin_mixed(ws3, ys3, 3, n)) {
                lin(B.wq, xn_, qg_, n, xq_);
                lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
            }
        }
        for (int i = 0, m; i < n; i += m) {
            const Row& r = rows_of_[i];
            const long long* ai = at + 2 * i;
            m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
            head_norm_rope(qg_ + 2 * (size_t) i * hq, 2 * head_dim_, fp(B.q_norm), q_ + (size_t) i * hq, head_dim_,
                           n_head_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
            head_norm_rope(kraw_ + (size_t) i * kv, head_dim_, fp(B.k_norm), k_ + (size_t) i * kv, head_dim_,
                           n_kv_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
            uint16_t* hk = q8_hot ? nullptr : basinkv_->hot_k_seq(r.seq, bl);
            uint16_t* hv = q8_hot ? nullptr : basinkv_->hot_v_seq(r.seq, bl);
            const Kvq8 kq8 = q8_hot ? Kvq8{basinkv_->hot_k_q8_seq(r.seq, bl), basinkv_->hot_k_scale_seq(r.seq, bl), kv}
                                    : Kvq8{};
            const Kvq8 vq8 = q8_hot ? Kvq8{basinkv_->hot_v_q8_seq(r.seq, bl), basinkv_->hot_v_scale_seq(r.seq, bl), kv}
                                    : Kvq8{};
            if (graph_cap) {
                if (m != 1) throw std::logic_error("BasinKV graph capture supports single-token decode per sequence only");
                if (use_qsa_sel) throw std::logic_error("BasinKV-QSA does not support graph capture");
                basinkv_->append_decode_token_graph_seq_f32(r.seq, bl, k_ + (size_t) i * kv, v_ + (size_t) i * kv, ai, st_);
                const long long* d_epos = basinkv_->d_eff_pos_seq(r.seq, bl);
                const int64_t keep = pos_;
                pos_ = r.pos;
                const int sized = room(1);
                pos_ = keep;
                const int eff_room = r.pos < res ? std::min({sized, res, opt_.max_context}) : std::min(res, opt_.max_context);
                const int64_t bucket_pos = r.pos < res ? r.pos : (int64_t) res - 1;
                if (!(fdec_ && bucket_pos >= fdec_from_ &&
                      (q8_hot ? fdec_q8(q_ + (size_t) i * hq, kq8, vq8, r.pos, 1, d_epos, eff_room,
                                        att_ + (size_t) i * hq, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                        score_floats_, st_)
                              : fdec_f16(q_ + (size_t) i * hq, hk, hv, r.pos, 1, d_epos, eff_room,
                                         att_ + (size_t) i * hq, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                         score_floats_, st_))))
                    attend(q_ + (size_t) i * hq, hk, hv, r.pos, 1, score_, chunk_, att_ + (size_t) i * hq, head_dim_,
                           n_head_, n_kv_, attn_scale_, st_, 0, 0, false, d_epos, eff_room, 0, kq8, vq8, nullptr,
                           score_floats_);
                basinkv_->submit_lookahead_graph_seq_f32(r.seq, bl, q_ + (size_t) i * hq, st_);
            } else if (m == 1) {
                basinkv_->append_decode_token_seq_f32(r.seq, bl, k_ + (size_t) i * kv, v_ + (size_t) i * kv,
                                                      (int32_t) r.pos, st_);
                const int64_t epos = basinkv_->effective_pos(r.pos);
                if (!(fdec_ && epos >= fdec_from_ &&
                      (q8_hot ? fdec_q8(q_ + (size_t) i * hq, kq8, vq8, epos, 1, nullptr, 0, att_ + (size_t) i * hq,
                                        head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_)
                              : fdec_f16(q_ + (size_t) i * hq, hk, hv, epos, 1, nullptr, 0, att_ + (size_t) i * hq,
                                         head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_))))
                    attend(q_ + (size_t) i * hq, hk, hv, epos, 1, score_, chunk_, att_ + (size_t) i * hq, head_dim_,
                           n_head_, n_kv_, attn_scale_, st_, 0, 0, false, nullptr, 0, 0, kq8, vq8, nullptr,
                           score_floats_);
                if (use_qsa_sel) basin_qsa_select_seq(B, r.seq, r.pos, 1, i, ai);
                else basinkv_->submit_lookahead_seq_f32(r.seq, bl, q_ + (size_t) i * hq, st_);
            } else {
                const int blk_sz = basinkv_->config().block_size;
                for (int off = 0; off < m;) {
                    const int64_t cur_pos = r.pos + off;
                    const int rem_in_blk = blk_sz - (int) (cur_pos % blk_sz);
                    const int seg_n = std::min(m - off, rem_in_blk);
                    for (int t = 0; t < seg_n; ++t) {
                        const size_t row_off = (size_t) (i + off + t) * kv;
                        basinkv_->append_decode_token_seq_f32(r.seq, bl, k_ + row_off, v_ + row_off,
                                                              (int32_t) (cur_pos + t), st_);
                    }
                    const int64_t epos = basinkv_->effective_pos(cur_pos);
                    const float* q_seg = q_ + (size_t) (i + off) * hq;
                    float* out_seg = att_ + (size_t) (i + off) * hq;
                    if (!(fdec_ && epos >= fdec_from_ &&
                          (q8_hot ? fdec_q8(q_seg, kq8, vq8, epos, seg_n, nullptr, 0, out_seg, head_dim_, n_head_,
                                            n_kv_, attn_scale_, score_, score_floats_, st_)
                                  : fdec_f16(q_seg, hk, hv, epos, seg_n, nullptr, 0, out_seg, head_dim_, n_head_, n_kv_,
                                             attn_scale_, score_, score_floats_, st_))))
                        attend(q_seg, hk, hv, epos, seg_n, score_, chunk_, out_seg, head_dim_, n_head_, n_kv_,
                               attn_scale_, st_, 0, 0, false, nullptr, 0, 0, kq8, vq8, nullptr, score_floats_);
                    off += seg_n;
                }
                if (use_qsa_sel) basin_qsa_select_seq(B, r.seq, r.pos, m, i, ai + 2 * (m - 1));
                else basinkv_->submit_lookahead_seq_f32(r.seq, bl, q_ + (size_t) (i + m - 1) * hq, st_);
            }
        }
        const bool q_wo =
#if defined(STRATA_GPU_METAL)
            opt_.metal_optimize &&
#endif
            B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
            !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
            ((n_head_ * head_dim_) % 32 == 0);
        if (q_wo) {
            q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
            lin(B.wo, att_, ao_, n, q8_);
        } else {
            mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
            lin(B.wo, att_, ao_, n);
        }
        return;
    }

    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const bool q4 = opt_.kv_format == KvFmt::kQ4_0;
    const bool codes = q8 || q4;
    const int ring = kv_ring();
    const size_t iq = (size_t) idx_heads_ * idx_dim_;

    if (B.idx_block > 0) {
        lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
        if (n <= Q4IdxSeqs::kMax) {
            Q4IdxSeqs iseq;
            for (int r = 0; r < n; ++r) {
                iseq.raw_ring[r] = (float*) seq_buf(rows_of_[r].seq, B.idx_raw_ring);
                iseq.pool[r] = (float*) seq_buf(rows_of_[r].seq, B.idx_pool);
            }
            q4_idx_store_pool_seqs(idx_kraw_, fp(B.idx_k_norm), iseq, at, idx_dim_, B.idx_block, n_rot_,
                                   theta_scale_, sections_, n, rms_eps_, st_);
#if defined(STRATA_GPU_METAL)
        } else if (n <= 64 && opt_.metal_optimize &&
                   (q4_metal_batch_attn_wide_enabled() || q4_metal_batch_idx_seqs_enabled())) {
            for (int off = 0; off < n; ) {
                int end = off;
                while (end < n) {
                    const int m = (end + 1 < n && rows_of_[end + 1].seq == rows_of_[end].seq) ? 2 : 1;
                    if (end - off + m > Q4IdxSeqs::kMax) break;
                    end += m;
                }
                if (end == off) end = std::min(n, off + Q4IdxSeqs::kMax);
                const int cnt = end - off;
                Q4IdxSeqs iseq;
                for (int r = 0; r < cnt; ++r) {
                    iseq.raw_ring[r] = (float*) seq_buf(rows_of_[off + r].seq, B.idx_raw_ring);
                    iseq.pool[r] = (float*) seq_buf(rows_of_[off + r].seq, B.idx_pool);
                }
                q4_idx_store_pool_seqs(idx_kraw_ + (size_t) off * (size_t) idx_dim_, fp(B.idx_k_norm), iseq,
                                       at + 2 * off, idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, cnt,
                                       rms_eps_, st_);
                off = end;
            }
#endif
        } else {
            for (int i = 0, m; i < n; i += m) {
                const Row& r = rows_of_[i];
                m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
                q4_idx_store_pool(idx_kraw_ + (size_t) i * idx_dim_, fp(B.idx_k_norm),
                                  (float*) seq_buf(r.seq, B.idx_raw_ring), (float*) seq_buf(r.seq, B.idx_pool),
                                  idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, 0, 0, m, rms_eps_, st_,
                                  at + 2 * i, nullptr);
            }
        }
    }

    {
        const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
        float* ys3[3] = {qg_, kraw_, v_};
        if (!lin_mixed(ws3, ys3, 3, n)) {
            lin(B.wq, xn_, qg_, n, xq_);
            lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
        }
    }

    // Check if any sequence exceeds idx_top_k_ (requiring QSA sparse path).
    bool any_sparse = false;
    if (B.idx_block > 0) {
        for (int i = 0, m; i < n; i += m) {
            const Row& r = rows_of_[i];
            m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
            const int64_t keep = pos_;
            pos_ = r.pos;
            const int sized = room(m);
            pos_ = keep;
            if (sized > idx_top_k_) {
                any_sparse = true;
                break;
            }
        }
        if (any_sparse) {
#if !defined(STRATA_GPU_METAL)
            head_norm_rope_rows(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_,
                                theta_scale_, n, rms_eps_, st_, sections_, at + 1);
#else
            for (int i = 0, m; i < n; i += m) {
                m = i + 1 < n && rows_of_[i + 1].seq == rows_of_[i].seq ? 2 : 1;
                head_norm_rope(idx_qraw_ + (size_t) i * iq, idx_dim_, fp(B.idx_q_norm), idx_q_ + (size_t) i * iq,
                               idx_dim_, idx_heads_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr,
                               sections_, at + 2 * i + 1);
            }
#endif
        }
    }

    bool kv_stored_metal = false;
#if defined(STRATA_GPU_METAL)
    if (!any_sparse && !q4 && ring == 0 && head_dim_ == 256 &&
        n >= 1 && n <= 64 && opt_.metal_optimize && q4_metal_batch_attn_wide_enabled()) {
        for (int i = 0, m; i < n; i += m) {
            const Row& r = rows_of_[i];
            const long long* ai = at + 2 * i;
            m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
            head_norm_rope(qg_ + 2 * (size_t) i * hq, 2 * head_dim_, fp(B.q_norm), q_ + (size_t) i * hq, head_dim_,
                           n_head_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
            head_norm_rope(kraw_ + (size_t) i * kv, head_dim_, fp(B.k_norm), k_ + (size_t) i * kv, head_dim_,
                           n_kv_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        }
        const bool q_wo_metal =
            opt_.metal_optimize && B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
            !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
            ((n_head_ * head_dim_) % 32 == 0);
        const size_t q8_row_b = q_wo_metal ? kernels::native_q8_1_bytes(n_head_ * head_dim_) : 0u;
        bool all_attended = true;
        for (int off = 0; off < n; ) {
            int end = off;
            while (end < n) {
                const int m = (end + 1 < n && rows_of_[end + 1].seq == rows_of_[end].seq) ? 2 : 1;
                if (end - off + m > Q4MetalKvSeqs::kMax) break;
                end += m;
            }
            if (end == off) end = std::min(n, off + Q4MetalKvSeqs::kMax);
            const int cnt = end - off;
            Q4MetalKvSeqs kv_seqs{};
            kv_seqs.n_rows = cnt;
            kv_seqs.is_q8 = q8 ? 1 : 0;
            int max_room = 1;
            for (int r = 0; r < cnt; ++r) {
                const int seq = rows_of_[off + r].seq;
                if (q8) {
                    kv_seqs.k_data[r] = seq_buf(seq, B.k_codes);
                    kv_seqs.k_scales[r] = seq_buf(seq, B.k_scales);
                    kv_seqs.v_data[r] = seq_buf(seq, B.v_codes);
                    kv_seqs.v_scales[r] = seq_buf(seq, B.v_scales);
                } else {
                    kv_seqs.k_data[r] = seq_buf(seq, B.keys);
                    kv_seqs.v_data[r] = seq_buf(seq, B.vals);
                }
                const int64_t keep = pos_;
                pos_ = rows_of_[off + r].pos;
                const int rm = room(1);
                pos_ = keep;
                if (rm > max_room) max_room = rm;
            }
            q4_kv_store_seqs_metal(k_ + (size_t) off * kv, v_ + (size_t) off * kv, kv_seqs, at + 2 * off, (int) kv,
                                   st_);
            if (all_attended) {
                if (!q4_attend_seqs_256_metal(
                        q_ + (size_t) off * hq, kv_seqs, at + 2 * off, max_room,
                        q_wo_metal ? nullptr : (att_ + (size_t) off * hq),
                        qg_ + (size_t) off * (size_t) (2 * hq),
                        q_wo_metal ? (static_cast<uint8_t*>(q8_) + (size_t) off * q8_row_b) : nullptr,
                        n_head_, n_kv_, attn_scale_, st_)) {
                    all_attended = false;
                }
            }
            off = end;
        }
        kv_stored_metal = true;
        if (all_attended) {
            lin(B.wo, att_, ao_, n, q_wo_metal ? q8_ : nullptr);
            return;
        }
    }
#endif

    for (int i = 0, m; i < n; i += m) {
        const Row& r = rows_of_[i];
        const long long* ai = at + 2 * i;
        m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
        if (!kv_stored_metal) {
            head_norm_rope(qg_ + 2 * (size_t) i * hq, 2 * head_dim_, fp(B.q_norm), q_ + (size_t) i * hq, head_dim_,
                           n_head_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
            head_norm_rope(kraw_ + (size_t) i * kv, head_dim_, fp(B.k_norm), k_ + (size_t) i * kv, head_dim_,
                           n_kv_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        }
        if (ring > 0) {
            store_ring(B, r.pos, m, k_ + (size_t) i * kv, v_ + (size_t) i * kv);
            if (B.idx_block > 0 && r.pos + m > qsa_dense_limit(B.idx_block))
                attn_stream_qsa(B, il, r.pos, m, q_ + (size_t) i * hq, att_ + (size_t) i * hq,
                                idx_q_ + (size_t) i * iq, (const float*) seq_buf(r.seq, B.idx_pool));
            else
                attn_stream_dense(B, il, r.pos, m, q_ + (size_t) i * hq, att_ + (size_t) i * hq);
            continue;
        }
        Kvq8 kq{}, vq{};
        uint16_t *kc = nullptr, *vc = nullptr;
        if (q4) {
            kq = {(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales), 0};
            vq = {(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales), 0};
            block_q4_0* kb = (block_q4_0*) seq_buf(r.seq, B.k_q4);
            block_q4_0* vb = (block_q4_0*) seq_buf(r.seq, B.v_q4);
            store_q4_at(k_ + (size_t) i * kv, kb, (int) kv, ai, m, 0, st_);
            store_q4_at(v_ + (size_t) i * kv, vb, (int) kv, ai, m, 0, st_);
            dequant_q4_to_q8(kb, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, m, st_, ai);
            dequant_q4_to_q8(vb, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, m, st_, ai);
        } else if (q8) {
            kq = {(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales), kv_rs_};
            vq = {(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales), kv_rs_};
            if (!kv_stored_metal) {
                store_q8_at(k_ + (size_t) i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, m, 0, st_, kv_rs_);
                store_q8_at(v_ + (size_t) i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, m, 0, st_, kv_rs_);
            }
        } else {
            kc = (uint16_t*) seq_buf(r.seq, B.keys);
            vc = (uint16_t*) seq_buf(r.seq, B.vals);
            if (!kv_stored_metal) {
                store_f16_at(k_ + (size_t) i * kv, kc, (int) kv, ai, m, 0, st_);
                store_f16_at(v_ + (size_t) i * kv, vc, (int) kv, ai, m, 0, st_);
            }
        }
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = room(m);
        pos_ = keep;
        if (B.idx_block > 0 && sized > idx_top_k_) {
            const int max_blocks = sized / B.idx_block;
            const float* pool = (const float*) seq_buf(r.seq, B.idx_pool);
            q4_qsa_score(idx_q_ + (size_t) i * iq, pool, score_, max_blocks, max_blocks,
                         idx_heads_, idx_dim_, B.idx_block, r.pos, m, st_, ai);
            q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                        qsa_top_blocks(B.idx_block), B.idx_block, r.pos, m, st_, ai);
            q4_qsa_attend(q_ + (size_t) i * hq, kc, vc, kq, vq, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                          att_ + (size_t) i * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                          attn_scale_, 0, st_);
        } else if (!(fdec_ && r.pos >= fdec_from_ &&
                     (codes ? fdec_q8(q_ + (size_t) i * hq, kq, vq, r.pos, m, ai, sized, att_ + (size_t) i * hq,
                                      head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_)
                            : fdec_f16(q_ + (size_t) i * hq, kc, vc, r.pos, m, ai, sized, att_ + (size_t) i * hq,
                                       head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_)))) {
            attend(q_ + (size_t) i * hq, kc, vc, r.pos, m, score_, chunk_, att_ + (size_t) i * hq, head_dim_, n_head_,
                   n_kv_, attn_scale_, st_, 0, 0, false, ai, sized, 0, kq, vq);
        }
    }
    const bool q_wo =
#if defined(STRATA_GPU_METAL)
        opt_.metal_optimize &&
#endif
        B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
        !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
        ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

// ---- Layer Composition & Output ----

void Qwen4::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    if (il == lo_) {
        gr_deferred_write_ = false;
        gr_deferred_moe_combine_ = false;
    }
    const bool deferred = gr_deferred_write_;
    const bool deferred_mc = gr_deferred_moe_combine_;
    gr_deferred_write_ = false;
    gr_deferred_moe_combine_ = false;
    void* const ffn_xh_dst = std::exchange(agg_ffn_xh_dst_, nullptr);
    agg_ffn_xh_written_ = false;
    gr_attn_xh_ = nullptr;
    gr_xq_stale_ = false;
    sh_gu_mode_ = 0;
    if (B.has_ple) {
        ple(B, n);
        dbg("ple", il, r_, hc_dim_);
    }
    void* attn_xh_dst = nullptr;
#if defined(STRATA_GPU_METAL)
    if (q4_prefill_f16_ && !half_sum_guard_ && n >= kStageRows && !rows_of_ && !prompt_lent_ && !work_lent_ &&
        mqx_ != nullptr && mm_rows_active(n_embd_) && (size_t) n * (size_t) n_embd_ * 2 <= mqx_bytes_) {
        attn_xh_dst = mqx_;
    }
#endif
    if (deferred) {
#if defined(STRATA_GPU_METAL)
        if (deferred_mc) {
            const Q4GrMoeCombine mc{sh_fo_, sg_, d_, d_wts_, n_used_};
            if (gr_read_after_write(B.hc_attn, r_, fo_, gr_inj_ffn_, xn_, xq_, gr_inj_attn_, n, &mc, attn_xh_dst))
                gr_attn_xh_ = attn_xh_dst;
        } else {
            if (gr_read_after_write(B.hc_attn, r_, fo_, gr_inj_ffn_, xn_, xq_, gr_inj_attn_, n, nullptr, attn_xh_dst))
                gr_attn_xh_ = attn_xh_dst;
        }
#else
        (void) deferred_mc;
        gr_read_after_write(B.hc_attn, r_, fo_, gr_inj_ffn_, xn_, xq_, gr_inj_attn_, n);
#endif
    } else {
        if (gr_read(B.hc_attn, r_, xn_, xq_, gr_inj_attn_, n, attn_xh_dst)) gr_attn_xh_ = attn_xh_dst;
    }
    dbg("attn_in", il, xn_, n_embd_);
    if (B.gdn) gdn(B, n);
    else attn(B, il, pos_, n);
    gr_attn_xh_ = nullptr;
    dbg("attn", il, ao_, n_embd_);
    agg_ffn_xh_written_ =
        gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, n, nullptr, ffn_xh_dst);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) {
#if defined(STRATA_GPU_METAL)
        if (can_moe_parallel_wave(L, il, n)) {
            const bool use_fused_sh = can_sh_gu_swiglu_q8(L, il, n);
            {
                gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
                router_scores(L, n);
                if (use_fused_sh && launch_sh_gu_swiglu_q8(L, il, n)) {
                    sh_gu_mode_ = 1;
                } else {
                    // High-occupancy path for n <= 3 (n_ff_shexp/32 < 64 TGs): lin_pair uses 1024-TG fast1 (~647 GB/s)
                    // saturating all 64 M5 Ultra cores instead of 16-TG k1_gu_swiglu_q8 (~108 GB/s).
                    lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, xq_);
                    sh_gu_mode_ = 2;
                }
            }
            if (router_rows_to_host(n)) {
                copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
            }
        } else {
            moe_router(L, n);
        }
#else
        moe_router(L, n);
#endif
    }
}

void Qwen4::layer_tail(Layer&, int il, int n) {
    bool tap_done = false;
#if defined(STRATA_GPU_METAL)
    if (std::exchange(moe_left_, false)) {
        // Materialize combined MoE + GR write ONCE at full 64-core occupancy (64*n TGs) so the next layer's
        // hc_attn gr_read runs full-occupancy q4_gr_fused_down_a0 (~198 GB/s) with zero fo_ round-trip and
        // zero 132x redundant combine across experts. Works uniformly across n=1..8 and all 10 B6 boundaries.
        const bool is_tap = df2_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size() &&
                            df2_tap_slot_[(size_t) il] >= 0;
        float* tap_dst = nullptr;
        int64_t tap_stride = 0;
        if (is_tap && !in_read_ && df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
            const int nt = df2_->n_taps();
            tap_dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) df2_tap_slot_[(size_t) il]) *
                                            (size_t) n_embd_;
            tap_stride = (int64_t) nt * n_embd_;
            tap_done = true;
        }
        q4_moe_combine_gr_write(r_, sh_fo_, sg_, d_, d_wts_, moe_left_scale_, d_ids_, gr_inj_ffn_,
                                tap_dst, tap_stride, n_embd_, n_used_, hc_, n, st_);
    } else {
        // Inside a whole-pass recording, defer the FFN residual write into the next layer's hc_attn
        // gr_read_after_write (eliminating 1 kernel dispatch, 1 memory barrier, and 1 full r_ round-trip per layer).
        const bool can_defer = whole_rec_ && !chunk_end_ && !opt_.dump && il + 1 < hi_ &&
                               !blocks_[(size_t) (il + 1)].has_ple &&
                               !(df2_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size() &&
                                 df2_tap_slot_[(size_t) il] >= 0);
        if (can_defer) {
            gr_deferred_write_ = true;
            gr_deferred_moe_combine_ = false;
            return;
        }
        q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, n, st_);
    }
#else
    if (std::exchange(moe_left_, false)) {
        float* tap_dst = nullptr;
        int64_t tap_stride = 0;
        if (df2_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size()) {
            const int slot = df2_tap_slot_[(size_t) il];
            if (slot >= 0 && !in_read_ && df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
                const int nt = df2_->n_taps();
                tap_dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                tap_stride = (int64_t) nt * n_embd_;
                tap_done = true;
            }
        }
        q4_moe_combine_gr_write(r_, fo_, sg_, d_, d_wts_, moe_left_scale_, d_ids_, gr_inj_ffn_,
                                tap_dst, tap_stride, n_embd_, n_used_, hc_, n, st_);
    } else {
        q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, n, st_);
    }
#endif
    dbg("l_last", il, r_, hc_dim_);
    if (!tap_done && df2_ && !rows_of_ && !in_step_ && !in_co_read_ && il < (int) df2_tap_slot_.size()) {
        const int slot = df2_tap_slot_[(size_t) il];
        if (slot >= 0) {
            const int nt = df2_->n_taps();
            if (!in_read_ && df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
                float* dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                DFlash2Drafter::tap_hc_mean(r_, dst, (int64_t) nt * n_embd_, n_embd_, hc_, n, st_);
            } else if (!recording_) {
#if defined(STRATA_GPU_METAL)
                if (d_df2_ring_) {
                    // Metal UMA zero-blit path: write HC mean directly into unified h_df2_ring_ (<=2 dispatches, 0 blits).
                    const int64_t p0 = pos_;
                    int off = 0;
                    while (off < n) {
                        const int rslot = (int) ((p0 + off) % kDf2Ring);
                        const int m = std::min(n - off, kDf2Ring - rslot);
                        float* dst = d_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                        DFlash2Drafter::tap_hc_mean(r_ + (size_t) off * (size_t) hc_dim_, dst,
                                                    (int64_t) nt * n_embd_, n_embd_, hc_, m, st_);
                        off += m;
                    }
                    df2_ring_dirty_ = true;
                } else
#endif
                {
                    // Prompt prefill (read() or large eval()): write HC mean into dead gr_gate_, then D2H into pinned ring.
                    DFlash2Drafter::tap_hc_mean(r_, gr_gate_, n_embd_, n_embd_, hc_, n, st_);
                    const size_t dpitch = (size_t) nt * (size_t) n_embd_ * sizeof(float);
                    const size_t spitch = (size_t) n_embd_ * sizeof(float);
                    const int64_t p0 = pos_;
                    int off = 0;
                    while (off < n) {
                        const int rslot = (int) ((p0 + off) % kDf2Ring);
                        const int m = std::min(n - off, kDf2Ring - rslot);
                        float* dst = h_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                        const float* src = gr_gate_ + (size_t) off * (size_t) n_embd_;
                        ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, (size_t) m, cudaMemcpyDeviceToHost,
                                             cs(st_)),
                           "df2 tap d2h");
                        off += m;
                    }
                    df2_ring_dirty_ = true;
                }
            }
        }
    }
}

void Qwen4::ensure_df2_owner_for_pos(int64_t pos0) {
    if (!df2_) return;
    if (df2_owner_seq_ == bound_ && df2_synced_pos_ == pos0) return;
    if (df2_early_n_ > 0) {
        std::string err;
        (void) df2_->early_commit_sync(err);
        df2_early_n_ = 0;
    }
    df2_pending_n_ = 0;
    df2_fused_n_ = 0;
    df2_->reset();
    df2_owner_seq_ = bound_;
    df2_synced_pos_ = pos0;
    df2_warm_tokens_ = 0;
}

bool Qwen4::df2_needs_seed() const {
    if (!df2_) return false;
    return df2_owner_seq_ != bound_ || df2_synced_pos_ != pos_ || df2_warm_tokens_ <= 0;
}

bool Qwen4::can_fuse_draft() const {
#if defined(STRATA_GPU_METAL)
    if (!metal_df2_fuse_next_enabled() || !df2_ || !df2_->has_device_embed()) return false;
    if (bell_ || in_read_ || df2_ring_dirty_ || df2_row_off_ != 0 || df2_in_replay_) return false;
    if (hybrid_df2_enabled() && (df2_owner_seq_ != bound_ || df2_synced_pos_ != pos_)) return false;
    return true;
#else
    return false;
#endif
}

bool Qwen4::fuse_draft_after_window(const int32_t* w, int t) {
#if defined(STRATA_GPU_METAL)
    if (!can_fuse_draft() || pass_ || !d_picks_ || !d_tok_ids_ || t < 1 || t > DFlash2Drafter::kMaxRows) return false;
    for (int i = 0; i < t; ++i) {
        if (image_at(pos_ + i) || w[i] < 0 || w[i] >= n_vocab_) return false;
    }
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - t);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return false;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);
    if (!d_tok_embd_ && h_tok_ids_) {
        std::memcpy(h_tok_ids_, w, (size_t) t * sizeof(int32_t));
        copy2(h_tok_ids_, d_tok_ids_, t, nullptr, nullptr, 0, st_);
    }
    std::string err;
    if (!df2_->draft_fused_after_window(df2_->landing(), t, d_picks_, d_tok_ids_, pos_, st_, err)) {
        std::fprintf(stderr, "strata-poly: fused DFlash2 draft skipped (%s)\n", err.c_str());
        return false;
    }
    df2_pending_n_ = 0;
    df2_early_n_ = 0;
    df2_fused_pos0_ = pos_;
    df2_fused_n_ = t;  // refined to exact right+1 in on_fused_draft_synced()
    return true;
#else
    (void) w;
    (void) t;
    return false;
#endif
}

void Qwen4::on_fused_draft_synced() {
#if defined(STRATA_GPU_METAL)
    if (!df2_ || !fused_draft_ready_) return;
    int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
    float probs[DFlash2Drafter::kMaxDrafts] = {};
    int right = 0;
    int32_t anchor = 0;
    df2_->read_fused_draft(toks, probs, &right, &anchor);
    const int nd = df2_->max_drafts();
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = nd;
    df2_fused_n_ = right + 1;
#endif
}

void Qwen4::flush_df2_pending() {
    if (!df2_ || df2_pending_n_ <= 0) return;
    ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap");
    std::string err;
    if (!df2_->context(df2_->landing(), df2_pending_n_, df2_pending_pos0_, err))
        throw std::runtime_error("DFlash2 context flush failed: " + err);
    df2_pending_n_ = 0;
}

void Qwen4::upload_df2_ring(int64_t pos0, int64_t n) {
    if (!df2_ || n <= 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "df2 ring sync");
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window : kDf2Ring;
    const int64_t end = pos0 + n;
    int64_t cur = std::max(pos0, end - keep);
    std::string err;
#if defined(STRATA_GPU_METAL)
    if (d_df2_ring_) {
        while (cur < end) {
            const int rslot = (int) (cur % kDf2Ring);
            const int m = (int) std::min<int64_t>(end - cur, (int64_t) (kDf2Ring - rslot));
            if (!df2_->context(d_df2_ring_ + (size_t) rslot * tap_floats, m, cur, err))
                throw std::runtime_error("DFlash2 prefill context failed: " + err);
            cur += m;
        }
        df2_ring_dirty_ = false;
        return;
    }
#endif
    while (cur < end) {
        const int rslot = (int) (cur % kDf2Ring);
        const int m = (int) std::min<int64_t>({(int64_t) kDf2StageRows, end - cur, (int64_t) (kDf2Ring - rslot)});
        ck(cudaMemcpy(d_df2_stage_, h_df2_ring_ + (size_t) rslot * tap_floats,
                      (size_t) m * tap_floats * sizeof(float), cudaMemcpyHostToDevice),
           "df2 stage h2d");
        if (!df2_->context(d_df2_stage_, m, cur, err))
            throw std::runtime_error("DFlash2 prefill context failed: " + err);
        cur += m;
    }
    df2_ring_dirty_ = false;
}

void Qwen4::on_trunk_done(int64_t pos0, int n) {
    if (!df2_ || !df2_early_commit_ || in_read_ || df2_in_replay_ || df2_ring_dirty_ || n < 1 ||
        n > DFlash2Drafter::kMaxRows)
        return;
    if (hybrid_df2_enabled() && (df2_owner_seq_ != bound_ || df2_synced_pos_ != pos0)) return;
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap");
    std::string err;
    if (df2_->commit_after(ev_df2_tap_, df2_->landing(), n, pos0, err)) {
        df2_early_pos0_ = pos0;
        df2_early_n_ = n;
    } else {
        df2_early_n_ = 0;
    }
}

void Qwen4::on_eval_done(int64_t pos0, int n) {
    if (basinkv_ && basinkv_->is_paged() && metal_bell_active_slots_ == 0) {
        const int32_t s = bound_;
        basinkv_->ensure_decode_headroom(&s, 1, 1, st_, /*allow_sync=*/true);
    }
    if (basinkv_ && draft_ && (int) blocks_.size() > n_layer_ && n > 0) {
        const int bl = blocks_[(size_t) n_layer_].basin_layer;
        if (bl >= 0 && basinkv_->seq_len_seq(bound_, bl) > (int32_t) (pos0 + n))
            basinkv_->truncate_layer_seq(bound_, bl, (int32_t) (pos0 + n), st_);
    }
    if (!df2_ || n <= 0) return;
    df2_early_n_ = 0;
    df2_fused_n_ = 0;
    ensure_df2_owner_for_pos(pos0);
    if (df2_ring_dirty_) {
        if (df2_pending_n_ > 0) flush_df2_pending();
        upload_df2_ring(pos0, n);
    } else {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap");
        df2_pending_pos0_ = pos0;
        df2_pending_n_ = n;
    }
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void Qwen4::on_read_done(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    df2_early_n_ = 0;
    df2_fused_n_ = 0;
    ensure_df2_owner_for_pos(pos0);
    if (df2_pending_n_ > 0) flush_df2_pending();
    if (df2_ring_dirty_) upload_df2_ring(pos0, n);
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void Qwen4::on_keep_replay(bool active) {
    in_keep_replay_ = active;
    if (!df2_) return;
    const size_t bytes =
        (size_t) DFlash2Drafter::kMaxRows * (size_t) df2_->n_taps() * (size_t) n_embd_ * sizeof(float);
    if (active) {
        df2_in_replay_ = true;
        df2_->wait_early_commit(st_);
        ck(cudaMemcpyAsync(d_df2_backup_, df2_->landing(), bytes, cudaMemcpyDeviceToDevice, cs(st_)), "df2 backup");
    } else {
        ck(cudaMemcpyAsync(df2_->landing(), d_df2_backup_, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "df2 restore");
        df2_in_replay_ = false;
    }
}

void Qwen4::on_keep(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    if (df2_fused_n_ > 0) {
        const bool exact = (df2_fused_pos0_ == pos0 && n == df2_fused_n_);
        df2_fused_n_ = 0;
        if (exact) {
            df2_pending_n_ = 0;
            df2_early_n_ = 0;
            df2_synced_pos_ = pos0 + n;
            df2_warm_tokens_ += n;
            return;
        }
        clear_fused_draft();
        df2_->reset();
        df2_pending_n_ = 0;
        df2_early_n_ = 0;
        df2_synced_pos_ = -1;
        df2_warm_tokens_ = 0;
        return;
    }
    if (df2_early_n_ > 0 && df2_early_pos0_ == pos0 && n <= df2_early_n_) {
        df2_early_n_ = 0;
        df2_pending_n_ = 0;
        df2_synced_pos_ = pos0 + n;
        df2_warm_tokens_ += n;
        return;
    }
    df2_early_n_ = 0;
    ensure_df2_owner_for_pos(pos0);
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap");
    df2_pending_pos0_ = pos0;
    df2_pending_n_ = n;
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void Qwen4::on_reset() {
    drain_ple_pending();
    drain_ple_prefetches();
#if defined(STRATA_GPU_METAL)
    if (bound_ == mtp_chain_bound_) {
        mtp_chain_n_ = 0;
        mtp_chain_pos_ = -1;
        mtp_chain_bound_ = -1;
    }
#endif
    if (df2_) {
        if (!hybrid_df2_enabled() || df2_owner_seq_ == bound_ || df2_owner_seq_ < 0) {
            df2_->reset();
            df2_pending_pos0_ = 0;
            df2_pending_n_ = 0;
            df2_early_pos0_ = 0;
            df2_early_n_ = 0;
            df2_fused_pos0_ = 0;
            df2_fused_n_ = 0;
            df2_ring_dirty_ = false;
            df2_owner_seq_ = bound_;
            df2_synced_pos_ = 0;
            df2_warm_tokens_ = 0;
            clear_fused_draft();
        }
    }
    if (basinkv_) basinkv_->reset_seq(bound_, st_);
}

void Qwen4::on_before_step(const int* seqs, int n) {
    if (!df2_) return;
    bool touches_owner = false;
    for (int i = 0; i < n; ++i) {
        if (seqs[i] == df2_owner_seq_) {
            touches_owner = true;
            break;
        }
    }
    if (touches_owner) {
        if (df2_early_n_ > 0) {
            std::string err;
            (void) df2_->early_commit_sync(err);
        }
        df2_pending_n_ = 0;
        df2_early_n_ = 0;
        df2_fused_n_ = 0;
        df2_synced_pos_ = -1;
        df2_warm_tokens_ = 0;
        clear_fused_draft();
    }
}

void Qwen4::guess_block(int32_t token) {
    block_n_ = 0;
    if (!df2_) return;
    ensure_df2_owner_for_pos(pos_);
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);

    int n_new = 0;
    int64_t pos0 = pos_;
    const float* taps = nullptr;
    if (df2_pending_n_ > 0) {
        if (df2_pending_pos0_ + df2_pending_n_ == pos_) {
            ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap");
            n_new = df2_pending_n_;
            pos0 = df2_pending_pos0_;
            taps = df2_->landing();
        }
        df2_pending_n_ = 0;
    }

    prefetch_ple_draft(token, 0);
    int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
    float probs[DFlash2Drafter::kMaxDrafts] = {};
    std::string err;
    if (!df2_->draft(taps, n_new, pos0, token, toks, probs, err))
        throw std::runtime_error("DFlash2 draft failed: " + err);
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
        prefetch_ple_draft(toks[i], i + 1);
    }
    block_n_ = nd;
}

void Qwen4::output_rows(int first, int rows, float* h) {
    gr_read(out_hc_, r_ + (size_t) first * (size_t) hc_dim_, h, nullptr, nullptr, rows);
}

// ---- MoE Routing & Shared Expert (same math as Qwen3.5) ----

void Qwen4::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    float mx = logits[0];
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
    double all = 0.0;
    for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (probs[e] > probs[best]) best = e;
        ids[k] = best;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.f;
    }
    const float denom = std::max(sum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] /= denom;
}

void Qwen4::slots_moved() {
    const bool want_dec = opt_.cache_bias > 0.f;
    const bool want_pf = opt_.prefill_cache_bias > 0.f;
    if (!want_dec && !want_pf) return;
    const size_t ne = (size_t) n_expert_;
    // Keep separate host buffers live until cudaStreamSynchronize() completes so async H2D copies never race.
    std::vector<float> b_dec, b_pf;
    if (want_dec) {
        b_dec.assign(layers_.size() * ne, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b_dec[il * ne + e] = opt_.cache_bias;
        }
        if (!cache_b_) cache_b_ = (float*) dmalloc(b_dec.size() * sizeof(float), "scratch");
        h2d(cache_b_, b_dec.data(), b_dec.size() * sizeof(float));
    }
    if (want_pf) {
        b_pf.assign(layers_.size() * ne, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b_pf[il * ne + e] = opt_.prefill_cache_bias;
        }
        if (!prefill_cache_b_) prefill_cache_b_ = (float*) dmalloc(b_pf.size() * sizeof(float), "scratch");
        h2d(prefill_cache_b_, b_pf.data(), b_pf.size() * sizeof(float));
    }
    ck(cudaStreamSynchronize(cs(st_)), "cache bias");
}

bool Qwen4::route_card(int il, int n, int32_t* ids, float* w) {
    if (consensus_routing_active(il, n) && d_slots_ && !h_slots_.empty()) {
        route_rows_consensus(rl_, d_slots_ + (size_t) il * n_expert_, n_expert_, n_used_, n, 1.f,
                             opt_.cache_bias, opt_.consensus_bias, opt_.cache_bias_from_rank, true, 0.f, ids, w, st_);
        return true;
    }
    const bool is_batched = il >= 0 && (size_t) il < layers_.size() && batched(layers_[(size_t) il], n);
    if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && !is_batched && n < kStageRows) {
        route_rows(rl_, n_expert_, n_used_, n, kGateSoftmaxLogitAdd, 1.f, cache_b_ + (size_t) il * n_expert_, nullptr,
                   true, 0.f, ids, w, st_, opt_.cache_bias_from_rank);
        return true;
    }
    if (is_batched && prefill_bias_active(n) && prefill_cache_b_) {
        route_rows(rl_, n_expert_, n_used_, n, kGateSoftmaxLogitAdd, 1.f,
                   prefill_cache_b_ + (size_t) il * n_expert_, nullptr, true, 0.f, ids, w, st_,
                   opt_.cache_bias_from_rank);
        return true;
    }
    route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
    return true;
}

bool Qwen4::fuse_sh_gate(const Layer& L, int il, int n) const {
#if defined(STRATA_GPU_METAL)
    if (!moe_sum_later(n) || il < 0 || il >= (int) blocks_.size()) return false;
    const Dev& g = L.gate_inp;
    const Dev& s = blocks_[(size_t) il].sh_gate_inp;
    return g.p && s.p && (g.type == kTypeF32 || g.type == kTypeBF16) && s.type == kTypeF32 &&
           g.n_in == s.n_in && g.scale == 1.0f && s.scale == 1.0f;
#else
    if (ahead_slots_ > 0 || n >= kStageRows || il < 0 || il >= (int) blocks_.size()) return false;
    const Dev& g = L.gate_inp;
    const Dev& s = blocks_[(size_t) il].sh_gate_inp;
    return g.p && s.p && g.type == s.type && (g.type == kTypeF32 || g.type == kTypeBF16) &&
           g.n_in == s.n_in && g.scale == 1.0f && s.scale == 1.0f;
#endif
}

void Qwen4::router_scores(const Layer& L, int n, const void* x_half) {
    const int il = (int) (&L - layers_.data());
    if (fuse_sh_gate(L, il, n)) {
#if defined(STRATA_GPU_METAL)
        q4_router_plus_shgate(L.gate_inp.p, L.gate_inp.type == kTypeBF16, fp(blocks_[(size_t) il].sh_gate_inp),
                              xn_, rl_, sg_, n_embd_, n_expert_, n, st_);
#else
        lin_pair(L.gate_inp, blocks_[(size_t) il].sh_gate_inp, xn_, rl_, sg_, n, q8_xq());
#endif
        return;
    }
    if (!x_half && gr_xq_stale_) {
        lin(L.gate_inp, xn_, rl_, n, nullptr);
        return;
    }
    Engine::router_scores(L, n, x_half);
}

#if defined(STRATA_GPU_METAL)
bool Qwen4::allow_planar_q8_tensor(const std::string& name) const {
    // Only dense trunk projection matrices consumed by native_mmvq / native_mmvq_many / Mmq::mul.
    // Explicitly excludes hc_* (GR fused kernels), output.weight (DFlash2/mmvq_indexed), blk.40 MTP,
    // and sh_gate/sh_up when PARALLEL_WAVES=1 reuses native_mmvq_ids_gu_swiglu_q8.
    if (name.find("blk.40.") != std::string::npos) return false;
    if (name.find("hc_") != std::string::npos) return false;
    if (name == "output.weight" || name == "token_embd.weight") return false;
    auto ends_with = [&](const char* suf) {
        const size_t sl = std::strlen(suf);
        return name.size() >= sl && name.compare(name.size() - sl, sl, suf) == 0;
    };
    if (ends_with("attn_qkv_gate.weight") || ends_with("attn_qkv.weight") || ends_with("attn_gate.weight") ||
        ends_with("ssm_beta_alpha.weight") || ends_with("ssm_alpha.weight") || ends_with("ssm_beta.weight") ||
        ends_with("ssm_out.weight") || ends_with("attn_q.weight") || ends_with("attn_k.weight") ||
        ends_with("attn_v.weight") || ends_with("attn_output.weight") || ends_with("ffn_down_shexp.weight")) {
        return true;
    }
    if (!q4_metal_parallel_waves_enabled() &&
        (ends_with("ffn_gate_shexp.weight") || ends_with("ffn_up_shexp.weight"))) {
        return true;
    }
    return false;
}

bool Qwen4::can_sh_gu_swiglu_q8(const Layer& L, int il, int n) const {
    if (!q4_metal_parallel_waves_enabled() || !opt_.metal_optimize) return false;
    if (n < 1 || n > 8 || n >= kStageRows || !xq_ || !sh_q8_ || !d_sh_tables_ || !d_sh_zero_ids_) return false;
    // Require >= 64 TGs (e.g. n >= 4 for n_ff_shexp=512) so 1-entry k1_gu_swiglu_q8 never starves 64-core M5 Ultra
    // (16 TGs at n=1 measured 108 GB/s vs 647 GB/s for 1024-TG lin_pair fast1).
    if ((n_ff_shexp_ % 32) != 0 || (n_embd_ % 32) != 0 || (n * (n_ff_shexp_ / 32)) < 64) return false;
    if (!L.sh_gate.p || !L.sh_up.p || L.sh_gate.type != L.sh_up.type) return false;
    if (L.sh_gate.scale != 1.0f || L.sh_up.scale != 1.0f) return false;
    if (!L.sh_down.p || L.sh_down.type == kTypeF32 || L.sh_down.type == kTypeBF16 || L.sh_down.scale != 1.0f)
        return false;
    if (!dense_ || dense_bytes_ == 0) return false;
    const uintptr_t base = reinterpret_cast<uintptr_t>(dense_);
    const uintptr_t end = base + dense_bytes_;
    const uintptr_t gp = reinterpret_cast<uintptr_t>(L.sh_gate.p);
    const uintptr_t up = reinterpret_cast<uintptr_t>(L.sh_up.p);
    if (gp < base || gp >= end || up <= gp || up >= end) return false;
    if (L.sh_gate.type != 8u && (n_embd_ % 256) != 0) return false;
    if (std::isfinite(clamp_shexp_[(size_t) il]) && clamp_shexp_[(size_t) il] > 0.f) return false;
    if (metal_planar_q8_registry_active() &&
        (metal_planar_q8_is_registered(L.sh_gate.p) || metal_planar_q8_is_registered(L.sh_up.p))) {
        return false;
    }
    return kernels::native_mmvq_ids_gu_swiglu_q8_supported((int) L.sh_gate.type);
}

bool Qwen4::can_sh_lin_pair_wave(const Layer& L, int il, int n) const {
    if (!q4_metal_parallel_waves_enabled() || !opt_.metal_optimize) return false;
    if (n < 1 || n > 8 || n >= kStageRows || !xq_ || !sh_q8_) return false;
    if (!L.sh_gate.p || !L.sh_up.p || !L.sh_down.p) return false;
    if (L.sh_gate.scale != 1.0f || L.sh_up.scale != 1.0f || L.sh_down.scale != 1.0f) return false;
    if (L.sh_down.type == kTypeF32 || L.sh_down.type == kTypeBF16 || (n_ff_shexp_ % 32) != 0) return false;
    if (std::isfinite(clamp_shexp_[(size_t) il]) && clamp_shexp_[(size_t) il] > 0.f) return false;
    return true;
}

bool Qwen4::launch_sh_gu_swiglu_q8(const Layer& L, int il, int n) {
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_);
    const size_t up_off = (size_t) (reinterpret_cast<uintptr_t>(L.sh_up.p) - reinterpret_cast<uintptr_t>(L.sh_gate.p));
    const kernels::MmvqIdsGuSwiglu gu{d_sh_tables_ + il, d_sh_zero_ids_, 0, up_off, xq_, xq_row, 1,
                                      sh_q8_, nullptr, false};
    return kernels::native_mmvq_ids_gu_swiglu_q8((int) L.sh_gate.type, gu, n, n_embd_, n_ff_shexp_, st_);
}

bool Qwen4::can_moe_parallel_wave(const Layer& L, int il, int n) const {
    if (!q4_metal_parallel_waves_enabled() || !opt_.metal_optimize || !L.moe) return false;
    if (!whole_rec_ || bell_ || !all_cached() || prefetch_k_ > 0 || rows_of_ || in_step_ || L.card != 1) return false;
    if (n < 1 || n > 8 || n >= kStageRows || L.gate_inp.scale != 1.0f) return false;
    if (!can_sh_gu_swiglu_q8(L, il, n) && !can_sh_lin_pair_wave(L, il, n)) return false;
    if (!kernels::native_mmvq_ids_supported((int) L.gu_type) ||
        !kernels::native_mmvq_ids_supported((int) L.u_type) ||
        !kernels::native_mmvq_ids_supported((int) L.d_type)) {
        return false;
    }
    return true;
}

bool Qwen4::moe_parallel_wave(Layer& L, int il, int n) {
    const int sh_mode = std::exchange(sh_gu_mode_, 0);
    if (sh_mode == 0 || !can_moe_parallel_wave(L, il, n)) return false;

    const int rr = n * n_used_;
    const void* const* table = d_slots_ + (size_t) il * n_expert_;
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_), ff = (size_t) n_ff_exp_;
    const bool defer_sum = moe_sum_later(n);
    float* const sh_dst = defer_sum ? sh_fo_ : fo_;

    // Wave 2 (ParallelScope): hide route_card (1 TG) behind sh_down (mode 1) or sh_swiglu_q8 (mode 2).
    bool sh_down_done = false;
    {
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
        if (!route_card(il, n, d_ids_, d_wts_)) {
            L.card = 0;
            return false;
        }
        if (sh_mode == 1) {
            lin(L.sh_down, h_, sh_dst, n, sh_q8_);
            sh_down_done = true;
        } else {
            kernels::native_swiglu_quantize_q8_1(g_, u_, sh_q8_, n_ff_shexp_, n, st_);
        }
    }

    void* const grp = (n > 2 && rr <= 256 && d_grp_) ? d_grp_ : nullptr;
    bool sh_gate_done = defer_sum;   // defer_sum: sg_ already computed by q4_router_plus_shgate; multiply deferred
    if (grp) {
        const bool par_grp = !sh_down_done || !sh_gate_done;
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_grp);
        kernels::native_mmvq_ids_group(d_ids_, rr, grp, st_);
        if (!sh_down_done) {
            lin(L.sh_down, h_, sh_dst, n, sh_q8_);
            sh_down_done = true;
        } else if (!sh_gate_done) {
            q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
            sh_gate_done = true;
        }
    }

    // Wave 3: routed gate+up(+SwiGLU+Q8_1), overlapping sh_down (mode 2) or q4_shexp_gate_mul (mode 1, FE=0).
    bool fused_q8 = false;
    const bool can_routed_gu_q8 = opt_.metal_optimize && !L.mixed() && !(situ_beta_ > 0.f) && !gelu_ &&
                                  (!std::isfinite(clamp_exp_[(size_t) il]) || clamp_exp_[(size_t) il] <= 0.f) &&
                                  L.h_s_gate.empty() && L.h_s_up.empty() && (n_ff_exp_ % 32 == 0) &&
                                  kernels::native_mmvq_ids_gu_swiglu_q8_supported((int) L.gu_type);
    if (can_routed_gu_q8) {
        const bool par_w3 = !sh_down_done || !sh_gate_done;
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_w3);
        const kernels::MmvqIdsGuSwiglu gu{table, d_ids_, 0, L.gu_bytes, xq_, xq_row, n_used_,
                                          q8_, grp, grp != nullptr};
        fused_q8 = kernels::native_mmvq_ids_gu_swiglu_q8((int) L.gu_type, gu, rr, n_embd_, n_ff_exp_, st_);
        if (!sh_down_done) {
            lin(L.sh_down, h_, sh_dst, n, sh_q8_);
            sh_down_done = true;
        } else if (!sh_gate_done) {
            q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
            sh_gate_done = true;
        }
    }
    if (!fused_q8) {
        {
            const bool par_w3 = !sh_down_done || !sh_gate_done;
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_w3);
            const kernels::MmvqIds gate_up{table, d_ids_, 0, xq_, xq_row, n_used_, g_, 2 * ff, lane_slots_, grp,
                                           grp != nullptr};
            kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, n_embd_, L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_, st_);
            if (L.mixed()) {
                const kernels::MmvqIds up{table, d_ids_, L.gu_bytes, xq_, xq_row, n_used_, g_ + ff, 2 * ff,
                                          lane_slots_, grp, grp != nullptr};
                kernels::native_mmvq_ids((int) L.u_type, up, rr, n_embd_, n_ff_exp_, st_);
            }
            if (!sh_down_done) {
                lin(L.sh_down, h_, sh_dst, n, sh_q8_);
                sh_down_done = true;
            } else if (!sh_gate_done) {
                q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
                sh_gate_done = true;
            }
        }
        const ExpertScales es = expert_scales(L, d_ids_);
        if (situ_beta_ > 0.f) {
            situ_rows(g_, h_, n_ff_exp_, rr, situ_beta_, situ_lb_, st_, q8_, &es);
            fused_q8 = true;
        } else if (gelu_) {
            geglu_rows(g_, h_, n_ff_exp_, rr, st_, &es);
        } else if ((!std::isfinite(clamp_exp_[(size_t) il]) || clamp_exp_[(size_t) il] <= 0.f) &&
                   L.h_s_gate.empty() && L.h_s_up.empty() && (n_ff_exp_ % 32 == 0)) {
            swiglu_rows_quantize_q8_1(g_, q8_, n_ff_exp_, rr, st_);
            fused_q8 = true;
        } else {
            swiglu_clamp_rows(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], st_, &es);
        }
    }

    // Wave 4: routed down projection (+ concurrent q4_shexp_gate_mul if sh_down finished in Wave 3 with FE=0).
    moe_left_scale_ = defer_sum && !L.h_s_down.empty() ? fp(L.s_down) : nullptr;
    if (!L.h_s_down.empty() && !moe_left_scale_) expert_weights(d_wts_, fp(L.s_down), d_ids_, rr, st_);
    if (!fused_q8) kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);
    {
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), !sh_gate_done);
        const kernels::MmvqIds down{table, d_ids_, L.gu2(), q8_, kernels::native_q8_1_bytes(n_ff_exp_), 1, d_,
                                    (size_t) n_embd_, lane_slots_, grp, grp != nullptr};
        kernels::native_mmvq_ids((int) L.d_type, down, rr, n_ff_exp_, n_embd_, st_);
        if (!sh_gate_done) {
            q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
            sh_gate_done = true;
        }
    }
    if (defer_sum) moe_left_ = true;
    else moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_);
    return true;
}
#endif

void Qwen4::moe_shared(const Layer& L, int il, int n) {
#if !defined(STRATA_GPU_METAL)
    const Dev* ws[2] = {&L.sh_gate, &L.sh_up};
    float* ys[2] = {g_, u_};
    if (!lin_mixed(ws, ys, 2, n)) lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, xq_);
    const bool q_down = L.sh_down.p && L.sh_down.type != kTypeF32 && L.sh_down.type != kTypeBF16 &&
                        !(mmq_ && n >= kStageRows && Mmq::fits((int) L.sh_down.type, L.sh_down.n_out, L.sh_down.n_in)) &&
                        (n_ff_shexp_ % 32 == 0);
    if (q_down) {
        q4_swiglu_clamp_q8_1(g_, u_, q8_, n_ff_shexp_, n, clamp_shexp_[(size_t) il], st_);
        lin(L.sh_down, h_, fo_, n, q8_);
    } else {
        swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
        lin(L.sh_down, h_, fo_, n);
    }
    if (!fuse_sh_gate(L, il, n)) lin(blocks_[(size_t) il].sh_gate_inp, xn_, sg_, n);
    if (!moe_sum_later(n)) mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
#else
    const bool defer_sum = moe_sum_later(n);
    float* const sh_dst = defer_sum ? sh_fo_ : fo_;
    if (can_sh_gu_swiglu_q8(L, il, n) && launch_sh_gu_swiglu_q8(L, il, n)) {
        lin(L.sh_down, h_, sh_dst, n, sh_q8_);
    } else {
        lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, q8_xq());
        const bool q_down = (!std::isfinite(clamp_shexp_[(size_t) il]) || clamp_shexp_[(size_t) il] <= 0.f) &&
                            n < kStageRows && L.sh_down.p &&
                            L.sh_down.type != kTypeF32 && L.sh_down.type != kTypeBF16 && (n_ff_shexp_ % 32 == 0);
        if (q_down) {
            kernels::native_swiglu_quantize_q8_1(g_, u_, q8_, n_ff_shexp_, n, st_);
            lin(L.sh_down, h_, sh_dst, n, q8_);
        } else {
            swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
            lin(L.sh_down, h_, sh_dst, n);
        }
    }
    if (!defer_sum) {
        q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
    }
#endif
}

void Qwen4::moe_shared_half(const Layer& L, int il, int n, const void* x_half) {
#if defined(STRATA_GPU_METAL)
    if (x_half && q4_prefill_f16_ && n >= kStageRows && !moe_sum_later(n)) {
        lin_half(L.sh_gate, xn_, g_, n, x_half);
        lin_half(L.sh_up, xn_, u_, n, x_half);
        const bool guard = half_sum_guard_ && Mmq::half_sums((int) L.sh_down.type);
        const bool down_f16 =
            !guard && mqx_ != nullptr && !prompt_lent_ && !work_lent_ &&
            (size_t) n * (size_t) n_ff_shexp_ * 2 <= mqx_bytes_ && mm_rows_active(n_ff_shexp_) &&
            L.sh_down.p != nullptr && L.sh_down.n_out > 0 &&
            (L.sh_down.type == kTypeBF16 ||
             (mmq_ && L.sh_down.type != kTypeF32 && Mmq::fits((int) L.sh_down.type, L.sh_down.n_out, L.sh_down.n_in)));
        if (down_f16 && swiglu_clamp_half(g_, u_, mqx_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_)) {
            lin_half(L.sh_down, h_, fo_, n, mqx_);
        } else {
            swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
            lin(L.sh_down, h_, fo_, n);
        }
        q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
        return;
    }
#else
    (void) x_half;
#endif
    moe_shared(L, il, n);
}

// ---- 4-Stream MTP Draft Block (blk.40) ----

void Qwen4::draft_input_q4(const int32_t* tokens, int64_t row, const float* h, int n, bool synced_metal) {
    const size_t e = (size_t) n_embd_;
#if defined(STRATA_GPU_METAL)
    bool used_gpu_embed = false;
    if (d_tok_embd_ && d_tok_ids_) {
        bool ok = true;
        for (int t = 0; t < n; ++t) {
            if (image_at(row + t)) {
                ok = false;
                break;
            }
            if (tokens[t] < 0 || tokens[t] >= n_vocab_)
                throw std::runtime_error("a token id is outside the vocabulary");
        }
        if (ok) {
            int32_t* direct_tid =
                (synced_metal && n < kStageRows) ? static_cast<int32_t*>(gpu::host_view(d_tok_ids_)) : nullptr;
            if (direct_tid) {
                std::memcpy(direct_tid, tokens, (size_t) n * sizeof(int32_t));
            } else {
                if (!ev_hr_) {
                    cudaEvent_t ev = nullptr;
                    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
                    ev_hr_ = ev;
                } else {
                    ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
                }
                if (ev_hr_alt_ && (size_t) n > ((size_t) rows_ / 2)) {
                    ck(cudaEventSynchronize((cudaEvent_t) ev_hr_alt_), "embed");
                }
                std::memcpy(h_tok_ids_, tokens, (size_t) n * sizeof(int32_t));
                if (n < kStageRows) copy2(h_tok_ids_, d_tok_ids_, n, nullptr, nullptr, 0, st_);
                else ck(cudaMemcpyAsync(d_tok_ids_, h_tok_ids_, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice,
                                        cs(st_)),
                        "token ids");
                ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
            }
            q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, cur_, n_embd_, 1, n,
                            1.0f, st_);
            used_gpu_embed = true;
        }
    }
    if (!used_gpu_embed) {
    float* direct_cur = (synced_metal && n < kStageRows) ? static_cast<float*>(gpu::host_view(cur_)) : nullptr;
#else
    (void) synced_metal;
    float* direct_cur = nullptr;
#endif
    if (direct_cur) {
        for (int t = 0; t < n; ++t) input(tokens[t], row + t, direct_cur + (size_t) t * e);
    } else {
        if (!ev_hr_) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_hr_ = ev;
        } else {
            ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
        }
        if (ev_hr_alt_ && (size_t) n > ((size_t) rows_ * (size_t) streams()) / 2) {
            ck(cudaEventSynchronize((cudaEvent_t) ev_hr_alt_), "embed");
        }
        const auto one = [&](int t) { input(tokens[t], row + t, h_r_ + (size_t) t * e); };
        if (n >= 64 && workers_) {
            for (int t = 0; t < n; ++t)
                if ((tokens[t] < 0 || tokens[t] >= n_vocab_) && !image_at(row + t))
                    throw std::runtime_error("a token id is outside the vocabulary");
            workers_->run(n, one);
        } else {
            for (int t = 0; t < n; ++t) one(t);
        }
        if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
        else ck(cudaMemcpyAsync(cur_, h_r_, (size_t) n * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
        ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    }
#if defined(STRATA_GPU_METAL)
    }
#endif

    // gr_xn_ is sized >= max(buf_rows_, 2) * hc_dim_, holding n * hc_ rows of 2*n_embd_ floats when n <= max(1, buf_rows_/2).
    // lin() enters the prompt MMQ path whenever rows >= kStageRows, which requires prompt/work buffers not to be lent
    // to the expert cache. When prompt_lent_ || work_lent_ (e.g. a prompt of < kStageRows tokens or keep() on an 8-16 GB
    // card), keep each lin() call strictly below kStageRows (chunked by <= 8, matching native_mmvq's 8-row tile).
    q4_mtp_eh_concat(cur_, h, fp(d_enorm_), fp(d_hnorm_), gr_xn_, n_embd_, hc_, n, rms_eps_, st_);
    const int total_s = n * hc_;
    if (total_s <= rows_ && !(prompt_lent_ || work_lent_)) {
        lin(d_proj_, gr_xn_, r_, total_s);
    } else {
        const int chunk = std::max(1, std::min({8, kStageRows - 1, rows_}));
        for (int s = 0; s < total_s; s += chunk) {
            const int ms = std::min(chunk, total_s - s);
            lin(d_proj_, gr_xn_ + (size_t) s * (size_t) (2 * n_embd_), r_ + (size_t) s * e, ms);
        }
    }
    gr_read(blocks_[(size_t) n_layer_].hc_attn, r_, xn_, xq_, gr_inj_attn_, n);
}

void Qwen4::block_attend(int64_t pos, int n) {
    Block& B = blocks_[(size_t) n_layer_];
    if (basinkv_on() && basinkv_ && B.basin_layer >= 0) {
        if (rows_of_) {
            for (int i = 0, m; i < n; i += m) {
                m = 1;
                while (i + m < n && rows_of_[i + m].seq == rows_of_[i].seq) ++m;
                const int32_t target = (int32_t) rows_of_[i].pos;
                if (basinkv_->seq_len_seq(rows_of_[i].seq, B.basin_layer) > target)
                    basinkv_->truncate_layer_seq(rows_of_[i].seq, B.basin_layer, target, st_);
                basinkv_->pad_zeros_seq(rows_of_[i].seq, B.basin_layer, target, st_);
            }
        } else {
            const int32_t target = (int32_t) pos;
            if (basinkv_->seq_len_seq(bound_, B.basin_layer) > target)
                basinkv_->truncate_layer_seq(bound_, B.basin_layer, target, st_);
            basinkv_->pad_zeros_seq(bound_, B.basin_layer, target, st_);
        }
    }
    attn(B, n_layer_, pos, n);
}

void Qwen4::block_rows(int64_t pos, int n) {
    Block& B = blocks_[(size_t) n_layer_];
    if (B.idx_block > 0 && !basinkv_on()) {
        lin(B.idx_k_proj, xn_, idx_kraw_, n);
        idx_store_pool(B, pos, n);
    }
    if (basinkv_on() && basinkv_ && B.basin_layer >= 0)
        basinkv_->pad_zeros_seq(bound_, B.basin_layer, (int32_t) pos, st_);
    attn_store(B, pos, n);
}

// K/V-only multi-sequence draft-block cache append for keep_step() (draft_rows_of(..., out == nullptr)):
// skips Q projection, Q RoPE, QSA/BasinKV/dense attention, BasinKV lookahead, output gate, and B.wo.
void Qwen4::block_rows_of(int n) {
    Block& B = blocks_[(size_t) n_layer_];
    const long long* at = at_;
    const size_t kv = (size_t) n_kv_ * head_dim_;

    if (basinkv_on()) {
        const int bl = B.basin_layer;
        if (basinkv_ && bl >= 0) {
            for (int i = 0, m; i < n; i += m) {
                m = 1;
                while (i + m < n && rows_of_[i + m].seq == rows_of_[i].seq) ++m;
                const int32_t target = (int32_t) rows_of_[i].pos;
                if (basinkv_->seq_len_seq(rows_of_[i].seq, bl) > target)
                    basinkv_->truncate_layer_seq(rows_of_[i].seq, bl, target, st_);
                basinkv_->pad_zeros_seq(rows_of_[i].seq, bl, target, st_);
            }
        }
        lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
        for (int i = 0, m; i < n; i += m) {
            const Row& r = rows_of_[i];
            const long long* ai = at + 2 * i;
            m = 1;
            while (i + m < n && rows_of_[i + m].seq == r.seq) ++m;
            head_norm_rope(kraw_ + (size_t) i * kv, head_dim_, fp(B.k_norm), k_ + (size_t) i * kv, head_dim_,
                           n_kv_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
            if (basinkv_ && bl >= 0) {
                for (int t = 0; t < m; ++t) {
                    const size_t row_off = (size_t) (i + t) * kv;
                    basinkv_->append_decode_token_seq_f32(r.seq, bl, k_ + row_off, v_ + row_off,
                                                          (int32_t) (r.pos + t), st_);
                }
            }
        }
        return;
    }

    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const bool q4 = opt_.kv_format == KvFmt::kQ4_0;
    const int ring = kv_ring();

    if (B.idx_block > 0) {
        lin(B.idx_k_proj, xn_, idx_kraw_, n);
        if (n <= Q4IdxSeqs::kMax) {
            Q4IdxSeqs iseq;
            for (int r = 0; r < n; ++r) {
                iseq.raw_ring[r] = (float*) seq_buf(rows_of_[r].seq, B.idx_raw_ring);
                iseq.pool[r] = (float*) seq_buf(rows_of_[r].seq, B.idx_pool);
            }
            q4_idx_store_pool_seqs(idx_kraw_, fp(B.idx_k_norm), iseq, at, idx_dim_, B.idx_block, n_rot_,
                                   theta_scale_, sections_, n, rms_eps_, st_);
#if defined(STRATA_GPU_METAL)
        } else if (n <= 64 && opt_.metal_optimize &&
                   (q4_metal_batch_attn_wide_enabled() || q4_metal_batch_idx_seqs_enabled())) {
            for (int off = 0; off < n; ) {
                int end = off;
                while (end < n) {
                    const int m = (end + 1 < n && rows_of_[end + 1].seq == rows_of_[end].seq) ? 2 : 1;
                    if (end - off + m > Q4IdxSeqs::kMax) break;
                    end += m;
                }
                if (end == off) end = std::min(n, off + Q4IdxSeqs::kMax);
                const int cnt = end - off;
                Q4IdxSeqs iseq;
                for (int r = 0; r < cnt; ++r) {
                    iseq.raw_ring[r] = (float*) seq_buf(rows_of_[off + r].seq, B.idx_raw_ring);
                    iseq.pool[r] = (float*) seq_buf(rows_of_[off + r].seq, B.idx_pool);
                }
                q4_idx_store_pool_seqs(idx_kraw_ + (size_t) off * (size_t) idx_dim_, fp(B.idx_k_norm), iseq,
                                       at + 2 * off, idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, cnt,
                                       rms_eps_, st_);
                off = end;
            }
#endif
        } else {
            for (int i = 0, m; i < n; i += m) {
                const Row& r = rows_of_[i];
                m = 1;
                while (i + m < n && rows_of_[i + m].seq == r.seq) ++m;
                q4_idx_store_pool(idx_kraw_ + (size_t) i * idx_dim_, fp(B.idx_k_norm),
                                  (float*) seq_buf(r.seq, B.idx_raw_ring), (float*) seq_buf(r.seq, B.idx_pool),
                                  idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, 0, 0, m, rms_eps_, st_,
                                  at + 2 * i, nullptr);
            }
        }
    }

    lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
    for (int i = 0, m; i < n; i += m) {
        const Row& r = rows_of_[i];
        const long long* ai = at + 2 * i;
        m = 1;
        while (i + m < n && rows_of_[i + m].seq == r.seq) ++m;
        head_norm_rope(kraw_ + (size_t) i * kv, head_dim_, fp(B.k_norm), k_ + (size_t) i * kv, head_dim_,
                       n_kv_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        if (ring > 0) {
            hold(r.seq);
            store_ring(B, r.pos, m, k_ + (size_t) i * kv, v_ + (size_t) i * kv);
        } else if (q4) {
            block_q4_0* kb = (block_q4_0*) seq_buf(r.seq, B.k_q4);
            block_q4_0* vb = (block_q4_0*) seq_buf(r.seq, B.v_q4);
            int8_t* kc = (int8_t*) seq_buf(r.seq, B.k_codes);
            uint16_t* ks = (uint16_t*) seq_buf(r.seq, B.k_scales);
            int8_t* vc = (int8_t*) seq_buf(r.seq, B.v_codes);
            uint16_t* vs = (uint16_t*) seq_buf(r.seq, B.v_scales);
            store_q4_at(k_ + (size_t) i * kv, kb, (int) kv, ai, m, 0, st_);
            store_q4_at(v_ + (size_t) i * kv, vb, (int) kv, ai, m, 0, st_);
            dequant_q4_to_q8(kb, kc, ks, (int) kv, m, st_, ai);
            dequant_q4_to_q8(vb, vc, vs, (int) kv, m, st_, ai);
        } else if (q8) {
            store_q8_at(k_ + (size_t) i * kv, (int8_t*) seq_buf(r.seq, B.k_codes),
                        (uint16_t*) seq_buf(r.seq, B.k_scales), (int) kv, ai, m, 0, st_, kv_rs_);
            store_q8_at(v_ + (size_t) i * kv, (int8_t*) seq_buf(r.seq, B.v_codes),
                        (uint16_t*) seq_buf(r.seq, B.v_scales), (int) kv, ai, m, 0, st_, kv_rs_);
        } else {
            store_f16_at(k_ + (size_t) i * kv, (uint16_t*) seq_buf(r.seq, B.keys), (int) kv, ai, m, 0, st_);
            store_f16_at(v_ + (size_t) i * kv, (uint16_t*) seq_buf(r.seq, B.vals), (int) kv, ai, m, 0, st_);
        }
    }
}

void Qwen4::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t dh = (size_t) hc_dim_;
    if (block_layer_ && first < n) {
        const int step_cap = std::max(1, std::min(buf_rows_ / 2, std::max(1, rows_ / hc_)));
        for (int at = first; at < n; at += step_cap) {
            const int m = std::min(step_cap, n - at);
            draft_input_q4(tokens + at, pos_ + at, hn_ + (size_t) at * dh, m);
            block_rows(pos_ + at, m);
        }
    }
    copy2(hn_ + (size_t) n * dh, hn_, hc_dim_, nullptr, nullptr, 0, st_);
    ahead_pos_ = -1;
}

void Qwen4::draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out) {
    if (n <= 0) return;
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    const size_t e = (size_t) n_embd_;
    const size_t dh = (size_t) hc_dim_;
    const int home = bound_;
    struct RestoreBound {
        Qwen4& e;
        int home;
        ~RestoreBound() {
            if (e.bound_ != home) {
                try { e.hold(home); } catch (...) {}
            }
        }
    } restore_bound{*this, home};
#if defined(STRATA_GPU_METAL)
    draft_bell_pending_ = false;
    struct DraftBellOff {
        Qwen4& e;
        const int unwinding = std::uncaught_exceptions();
        ~DraftBellOff() {
            if ((e.draft_bell_pending_ || e.bell_) && std::uncaught_exceptions() > unwinding) e.bell_unwind();
            e.draft_bell_pending_ = false;
            e.bell_ = false;
            e.bell_defer_ = false;
            e.metal_bell_slot_ = -1;
            e.metal_bell_prev_slot_ = -1;
        }
    } draft_bell_off{*this};
#endif

    const size_t half_hr_rows = ((size_t) rows_ * (size_t) streams()) / 2;
    const int cap = std::max(1, std::min({buf_rows_ / 2, kStageRows - 1, rows_}));
    for (int off = 0; off < n; off += cap) {
        const int m = std::min(cap, n - off);
        // Ping-pong between two disjoint halves of h_r_ and h_at_ so keep_step() -> draft_many() avoids
        // waiting on ev_hr_ for keep_step()'s K/V work before writing the next embeddings.
        const bool can_pp = half_hr_rows >= (size_t) m && h_at_stride_ >= (size_t) m * 2;
        const int slot = can_pp ? (hr_slot_ & 1) : 0;
        if (can_pp) hr_slot_ = slot ^ 1;
        void*& ev_slot = (slot == 0) ? ev_hr_ : ev_hr_alt_;
        if (!ev_slot) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_slot = ev;
        } else {
            ck(cudaEventSynchronize((cudaEvent_t) ev_slot), "embed");
        }
        if (!can_pp && ev_hr_alt_) ck(cudaEventSynchronize((cudaEvent_t) ev_hr_alt_), "embed");
        float* hr_dst = h_r_ + (slot ? half_hr_rows * e : 0u);
        long long* hat_dst = h_at_ + (slot ? h_at_stride_ : 0u);
#if defined(STRATA_GPU_METAL)
        bool gpu_emb_ok = d_tok_embd_ != nullptr && d_tok_ids_ != nullptr && h_tok_ids_ != nullptr;
        if (gpu_emb_ok) {
            for (int i = 0; i < m; ++i) {
                const Row& row = rows[off + i];
                hold(row.seq);
                if (image_at(row.pos)) {
                    gpu_emb_ok = false;
                    break;
                }
                if (tokens[off + i] < 0 || tokens[off + i] >= n_vocab_)
                    throw std::runtime_error("a token id is outside the vocabulary");
            }
        }
        if (gpu_emb_ok) {
            const size_t half_tid = (size_t) rows_ / 2;
            int32_t* htid_dst = h_tok_ids_ + ((can_pp && slot && half_tid >= (size_t) m) ? half_tid : 0u);
            for (int i = 0; i < m; ++i) {
                const Row& row = rows[off + i];
                hold(row.seq);
                hat_dst[2 * i] = row.pos;
                hat_dst[2 * i + 1] = turn(row.pos);
                htid_dst[i] = tokens[off + i];
            }
            copy2(hat_dst, at_, m * 2 * (int) (sizeof(long long) / 4), htid_dst, d_tok_ids_, m, st_);
            ck(cudaEventRecord((cudaEvent_t) ev_slot, cs(st_)), "embed");

            const bool can_graph =
                metal_mtp_chain_enabled() && opt_.graphs && all_cached() && !bell_ && !basinkv_on() &&
                kv_ring() == 0 && !opt_.dump && !prompt_scratch_ && off == 0 && m == n &&
                (out == nullptr || out == h_guesses_) && !(prompt_lent_ || work_lent_) &&
                (m * hc_ <= buf_rows_) &&
                (!out || (card_moe(m) && L.card != 0 &&
                          kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                          kernels::native_mmvq_ids_supported((int) L.u_type) &&
                          kernels::native_mmvq_ids_supported((int) L.d_type)));
            if (can_graph) {
                std::vector<int> gkey{out ? 1 : 0, m, mtp_dvocab_ ? 1 : 0};
                for (int i = 0; i < m; ++i) {
                    hold(rows[i].seq);
                    gkey.push_back(rows[i].seq);
                    gkey.push_back(head_key(n_layer_, 1));
                }
                auto git = draft_rows_graphs_.find(gkey);
                void* g = git != draft_rows_graphs_.end() ? git->second : nullptr;
                if (!g) {
                    auto cap_work = [&] {
                        struct RecGuard {
                            bool& rec;
                            bool& whole;
                            bool& mtp;
                            const Row*& ro;
                            ~RecGuard() {
                                rec = false;
                                whole = false;
                                mtp = false;
                                ro = nullptr;
                            }
                        } rg{recording_, whole_rec_, mtp_chain_rec_, rows_of_};
                        recording_ = true;
                        whole_rec_ = true;
                        mtp_chain_rec_ = true;
                        q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, cur_,
                                        n_embd_, 1, m, 1.0f, st_);
                        q4_mtp_eh_concat(cur_, step_h_, fp(d_enorm_), fp(d_hnorm_), gr_xn_, n_embd_, hc_, m,
                                         rms_eps_, st_);
                        lin(d_proj_, gr_xn_, r_, m * hc_);
                        gr_read(B.hc_attn, r_, xn_, xq_, gr_inj_attn_, m);
                        rows_of_ = rows;
                        n_rows_of_ = m;
                        if (out) block_attend(rows[0].pos, m);
                        else block_rows_of(m);
                        rows_of_ = nullptr;
                        if (out) {
                            gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, m);
                            moe_router(L, m);
                            moe_shared(L, n_layer_, m);
                            tok_ = nullptr;
                            moe_card(L, n_layer_, m);
                            q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, m, st_);
                            gr_read(d_hc_head_, r_, xn_, xq_, nullptr, m);
                            if (mtp_dvocab_) {
                                lin_indexed(output_, mtp_dvocab_, mtp_head_rows_, xn_, wlogits_, m, xq_);
                                finish_logits(wlogits_, m);
                                likeliest_rows_remap(wlogits_, mtp_head_rows_, m, mtp_dvocab_, out, st_);
                            } else {
                                Dev head = output_;
                                head.n_out = Engine::draft_rows();
                                lin(head, xn_, wlogits_, m, xq_);
                                finish_logits(wlogits_, m);
                                likeliest_rows(wlogits_, head.n_out, m, out, st_);
                            }
                        }
                    };
                    if (cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        bool cap_ok = true;
                        try {
                            cap_work();
                        } catch (...) {
                            cap_ok = false;
                            cudaGraph_t bad = nullptr;
                            (void) cudaStreamEndCapture(cs(st_), &bad);
                            if (bad) cudaGraphDestroy(bad);
                            throw;
                        }
                        cudaGraph_t graph = nullptr;
                        const cudaError_t ce = cudaStreamEndCapture(cs(st_), &graph);
                        if (cap_ok && ce == cudaSuccess && graph) {
                            cudaGraphExec_t exec = nullptr;
                            if (cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec) {
                                g = exec;
                                draft_rows_graphs_[gkey] = g;
                                recorded_ = true;
                            } else {
                                (void) cudaGetLastError();
                            }
                            cudaGraphDestroy(graph);
                        } else {
                            if (graph) cudaGraphDestroy(graph);
                            (void) cudaGetLastError();
                        }
                    }
                }
                if (g) {
                    on_graph_launch();
                    ck(cudaGraphLaunch((cudaGraphExec_t) g, cs(st_)), "draft_rows_of graph");
                    continue;
                }
            }
            q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, cur_, n_embd_, 1, m,
                            1.0f, st_);
        } else {
#endif
        for (int i = 0; i < m; ++i) {
            const Row& row = rows[off + i];
            hold(row.seq);
            hat_dst[2 * i] = row.pos;
            hat_dst[2 * i + 1] = turn(row.pos);
            input(tokens[off + i], row.pos, hr_dst + (size_t) i * e);
        }
        copy2(hat_dst, at_, m * 2 * (int) (sizeof(long long) / 4), hr_dst, cur_, m * n_embd_, st_);
        ck(cudaEventRecord((cudaEvent_t) ev_slot, cs(st_)), "embed");
#if defined(STRATA_GPU_METAL)
        }
#endif

        q4_mtp_eh_concat(cur_, step_h_ + (size_t) off * dh, fp(d_enorm_), fp(d_hnorm_),
                         gr_xn_, n_embd_, hc_, m, rms_eps_, st_);
        const int total_s = m * hc_;
        if (total_s <= buf_rows_ && !(prompt_lent_ || work_lent_)) {
            lin(d_proj_, gr_xn_, r_, total_s);
        } else {
            const int chunk = std::max(1, std::min({8, kStageRows - 1, buf_rows_}));
            for (int s = 0; s < total_s; s += chunk) {
                const int ms = std::min(chunk, total_s - s);
                lin(d_proj_, gr_xn_ + (size_t) s * (size_t) (2 * n_embd_), r_ + (size_t) s * e, ms);
            }
        }
        gr_read(B.hc_attn, r_, xn_, xq_, gr_inj_attn_, m);

        {
            struct Clear {
                const Row*& p;
                ~Clear() { p = nullptr; }
            } clear{rows_of_};
            rows_of_ = rows + off;
            n_rows_of_ = m;
            if (out) block_attend(rows[off].pos, m);
            else block_rows_of(m);
            rows_of_ = nullptr;
        }
        if (!out) continue;

        gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, m);
        moe_router(L, m);
#if defined(STRATA_GPU_METAL)
        const bool draft_bell = !all_cached() && bell_on(m) && card_moe(m) && L.card != 0 &&
                                metal_bell_slots_ >= 1 &&
                                kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                                kernels::native_mmvq_ids_supported((int) L.u_type) &&
                                kernels::native_mmvq_ids_supported((int) L.d_type);
        const bool draft_card = (all_cached() && card_moe(m) && L.card != 0 &&
                                 kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                                 kernels::native_mmvq_ids_supported((int) L.u_type) &&
                                 kernels::native_mmvq_ids_supported((int) L.d_type)) || draft_bell;
        if (draft_bell) {
            bell_ = true;
            bell_defer_ = false;
            metal_bell_base_ = gpu::metal::bell_begin_pass(static_cast<gpu::Stream>(st_), 1);
            metal_bell_active_slots_ = 1;
            if (metal_bell_ring_layer(L, n_layer_, m, 0, /*defer_cur=*/false)) {
                metal_bell_slot_ = 0;
                metal_bell_prev_slot_ = -1;
                draft_bell_pending_ = true;
                bell_counts_ |= true;
                moe_shared(L, n_layer_, m);
                tok_ = nullptr;
                moe_card(L, n_layer_, m);
                metal_bell_slot_ = -1;
                metal_bell_prev_slot_ = -1;
            } else {
                metal_bell_active_slots_ = 0;
                bell_ = false;
                draft_bell_pending_ = false;
                ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
                moe_shared(L, n_layer_, m);
                tok_ = nullptr;
                if (moe(L, n_layer_, m)) moe_add(m);
            }
        } else {
            if (!draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            moe_shared(L, n_layer_, m);
            tok_ = nullptr;
            if (!(draft_card && moe_card(L, n_layer_, m))) {
                if (draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
                if (moe(L, n_layer_, m)) moe_add(m);
            }
        }
#else
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, n_layer_, m);
        tok_ = nullptr;
        if (moe(L, n_layer_, m)) moe_add(m);
#endif
        q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, m, st_);
        gr_read(d_hc_head_, r_, xn_, xq_, nullptr, m);
#if defined(STRATA_GPU_METAL)
        if (mtp_dvocab_) {
            lin_indexed(output_, mtp_dvocab_, mtp_head_rows_, xn_, wlogits_, m, xq_);
            finish_logits(wlogits_, m);
            likeliest_rows_remap(wlogits_, mtp_head_rows_, m, mtp_dvocab_, out + off, st_);
        } else
#endif
        {
            Dev head = output_;
            head.n_out = Engine::draft_rows();
            lin(head, xn_, wlogits_, m, xq_);
            finish_logits(wlogits_, m);
            likeliest_rows(wlogits_, head.n_out, m, out + off, st_);
        }
#if defined(STRATA_GPU_METAL)
        if (draft_bell_pending_) {
            draft_bell_pending_ = false;
            ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "metal draft bell submit");
            bell_serve();
            bell_ = false;
        }
#endif
    }
}

void Qwen4::draft_step(int32_t token, int i) {
    prefetch_ple_draft(token, i);
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + hc_dim_;
    draft_input_q4(&token, pos_ + i, i == 0 ? hn_ : own, 1, /*synced_metal=*/true);
    block_attend(pos_ + i, 1);
    gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, 1);
    moe_router(L, 1);
#if defined(STRATA_GPU_METAL)
    const bool draft_bell = !all_cached() && bell_on(1) && card_moe(1) && L.card != 0 &&
                            metal_bell_slots_ >= 1 &&
                            kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                            kernels::native_mmvq_ids_supported((int) L.u_type) &&
                            kernels::native_mmvq_ids_supported((int) L.d_type);
    const bool draft_card = (all_cached() && card_moe(1) && L.card != 0 &&
                             kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                             kernels::native_mmvq_ids_supported((int) L.u_type) &&
                             kernels::native_mmvq_ids_supported((int) L.d_type)) || draft_bell;
    if (draft_bell) {
        bell_ = true;
        bell_defer_ = false;
        metal_bell_base_ = gpu::metal::bell_begin_pass(static_cast<gpu::Stream>(st_), 1);
        metal_bell_active_slots_ = 1;
        if (metal_bell_ring_layer(L, n_layer_, 1, 0, /*defer_cur=*/false)) {
            metal_bell_slot_ = 0;
            metal_bell_prev_slot_ = -1;
            draft_bell_pending_ = true;
            bell_counts_ |= true;
            moe_shared(L, n_layer_, 1);
            tok_ = nullptr;
            moe_card(L, n_layer_, 1);
            metal_bell_slot_ = -1;
            metal_bell_prev_slot_ = -1;
        } else {
            metal_bell_active_slots_ = 0;
            bell_ = false;
            draft_bell_pending_ = false;
            ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            moe_shared(L, n_layer_, 1);
            tok_ = nullptr;
            if (moe(L, n_layer_, 1)) moe_add(1);
        }
    } else
#else
    const bool draft_card = false;
#endif
    {
        if (!draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, n_layer_, 1);
        tok_ = nullptr;
        if (!(draft_card && moe_card(L, n_layer_, 1))) {
            if (draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            if (moe(L, n_layer_, 1)) moe_add(1);
        }
    }
    q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, 1, st_);
    // Save raw 4-stream residual for next chained draft step (i + 1)
    copy2(r_, own, hc_dim_, nullptr, nullptr, 0, st_);
    // Final MTP head collapses 4 streams via nextn.hc_head_* then projects via shared output.weight
    gr_read(d_hc_head_, r_, xn_, xq_, nullptr, 1);
#if defined(STRATA_GPU_METAL)
    if (mtp_dvocab_) {
        lin_indexed(output_, mtp_dvocab_, mtp_head_rows_, xn_, logits_, 1, xq_);
        finish_logits(logits_, 1);
        return;
    }
#endif
    Dev head = output_;
    head.n_out = Engine::draft_rows();
    lin(head, xn_, logits_, 1, xq_);
    finish_logits(logits_, 1);
}

bool Qwen4::try_mtp_chain_draft(int32_t token, int i, float* prob, int32_t* out_tok) {
#if !defined(STRATA_GPU_METAL)
    (void) token;
    (void) i;
    (void) prob;
    (void) out_tok;
    return false;
#else
    if (!metal_mtp_chain_enabled() || !draft_ || block_guess_ || !all_cached() || bell_ || !opt_.graphs ||
        !d_tok_embd_ || basinkv_on() || kv_ring() > 0 || opt_.dump || prompt_scratch_ ||
        !d_mtp_tok_ || !d_mtp_block_ || !d_mtp_at_ || !h_block_ || (prompt_lent_ || work_lent_)) {
        return false;
    }
    if (i > 0) {
        if (mtp_chain_pos_ == pos_ && mtp_chain_bound_ == bound_ && i < mtp_chain_n_ &&
            token == h_block_[i - 1].token) {
            *prob = h_block_[i].prob;
            *out_tok = h_block_[i].token;
            return true;
        }
        return false;
    }

    const int max_room = (int) std::min<int64_t>({(int64_t) metal_mtp_chain_k(), (int64_t) (opt_.window - 1),
                                                  opt_.max_context - pos_});
    if (max_room < 1 || max_room > 7) return false;
    // Every chained step must share the same attention room bucket (no power-of-2 boundary straddle).
    if (room_key(1) != room_key(max_room)) return false;
    for (int j = 0; j < max_room; ++j)
        if (image_at(pos_ + j)) return false;

    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    if (!L.moe || !card_moe(1) || L.card == 0 ||
        !kernels::native_mmvq_ids_supported((int) L.gu_type) ||
        !kernels::native_mmvq_ids_supported((int) L.u_type) ||
        !kernels::native_mmvq_ids_supported((int) L.d_type)) {
        return false;
    }
    auto* tok_hv = static_cast<int32_t*>(gpu::host_view(d_mtp_tok_));
    auto* blk_hv = static_cast<const Likeliest*>(gpu::host_view(d_mtp_block_));
    auto* at_hv = static_cast<long long*>(gpu::host_view(d_mtp_at_));
    if (!tok_hv || !blk_hv || !at_hv) return false;

    cover(pos_ + max_room);
    ck(cudaStreamSynchronize(cs(st_)), "mtp chain");

    tok_hv[0] = token;
    for (int j = 0; j < max_room; ++j) {
        at_hv[2 * j] = pos_ + j;
        at_hv[2 * j + 1] = turn(pos_ + j);
    }

    const std::vector<int> key{bound_, max_room, head_key(n_layer_, 1), mtp_dvocab_ ? 1 : 0, (int) snap_dtype_};
    auto it = mtp_chain_graphs_.find(key);
    void* g = it != mtp_chain_graphs_.end() ? it->second : nullptr;
    if (!g) {
        auto cap_work = [&] {
            struct ChainGuard {
                bool& rec;
                bool& whole;
                bool& mtp;
                long long*& at_ptr;
                long long* saved_at;
                ~ChainGuard() {
                    rec = false;
                    whole = false;
                    mtp = false;
                    at_ptr = saved_at;
                }
            } cg{recording_, whole_rec_, mtp_chain_rec_, at_, at_};
            recording_ = true;
            whole_rec_ = true;
            mtp_chain_rec_ = true;
            float* own = hn_ + hc_dim_;
            for (int j = 0; j < max_room; ++j) {
                at_ = d_mtp_at_ + 2 * j;
                q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_mtp_tok_ + j, cur_, n_embd_,
                                1, 1, 1.0f, st_);
                q4_mtp_eh_concat(cur_, j == 0 ? hn_ : own, fp(d_enorm_), fp(d_hnorm_), gr_xn_, n_embd_, hc_, 1,
                                 rms_eps_, st_);
                lin(d_proj_, gr_xn_, r_, hc_);
                gr_read(B.hc_attn, r_, xn_, xq_, gr_inj_attn_, 1);
                block_attend(pos_ + j, 1);
                gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, 1);
                moe_router(L, 1);
                moe_shared(L, n_layer_, 1);
                tok_ = nullptr;
                moe_card(L, n_layer_, 1);
                q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, 1, st_);
                copy2(r_, own, hc_dim_, nullptr, nullptr, 0, st_);
                gr_read(d_hc_head_, r_, xn_, xq_, nullptr, 1);
                if (mtp_dvocab_) {
                    lin_indexed(output_, mtp_dvocab_, mtp_head_rows_, xn_, logits_, 1, xq_);
                    finish_logits(logits_, 1);
                    q4_mtp_pick(logits_, mtp_head_rows_, mtp_dvocab_, d_mtp_tok_ + j + 1, d_mtp_block_ + j, st_);
                } else {
                    Dev head = output_;
                    head.n_out = Engine::draft_rows();
                    lin(head, xn_, logits_, 1, xq_);
                    finish_logits(logits_, 1);
                    q4_mtp_pick(logits_, head.n_out, nullptr, d_mtp_tok_ + j + 1, d_mtp_block_ + j, st_);
                }
            }
        };
        if (cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            bool cap_ok = true;
            try {
                cap_work();
            } catch (...) {
                cap_ok = false;
                cudaGraph_t bad = nullptr;
                (void) cudaStreamEndCapture(cs(st_), &bad);
                if (bad) cudaGraphDestroy(bad);
                throw;
            }
            cudaGraph_t graph = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(cs(st_), &graph);
            if (cap_ok && ce == cudaSuccess && graph) {
                cudaGraphExec_t exec = nullptr;
                if (cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec) {
                    g = exec;
                    mtp_chain_graphs_[key] = g;
                    recorded_ = true;
                } else {
                    (void) cudaGetLastError();
                }
                cudaGraphDestroy(graph);
            } else {
                if (graph) cudaGraphDestroy(graph);
                (void) cudaGetLastError();
            }
        }
    }
    if (!g) return false;

    on_graph_launch();
    ck(cudaGraphLaunch((cudaGraphExec_t) g, cs(st_)), "mtp chain graph");
    ck(cudaStreamSynchronize(cs(st_)), "mtp chain");
    for (int j = 0; j < max_room; ++j) h_block_[j] = blk_hv[j];
    block_n_ = max_room;
    mtp_chain_n_ = max_room;
    mtp_chain_pos_ = pos_;
    mtp_chain_bound_ = bound_;
    ahead_pos_ = pos_;
    ahead_tok_ = token;
    *prob = h_block_[0].prob;
    *out_tok = h_block_[0].token;
    return true;
#endif
}

// ---- State & Cache Serialization (Conversations / Checkpoints) ----

void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.has_ple && B.ple_hist) {
        const size_t ple_n = size_t(ple_hist_len_) * (size_t) hc_dim_;
        ck(cudaMemcpyAsync(dst + (size_t) (B.ple_hist - state_) * sizeof(float), B.ple_hist, ple_n * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "save ple_hist");
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        const auto& rg = ple_ring_[(size_t) bound_];
        for (int s = 0; s < n_prev; ++s)
            prev[s] = (pos >= s + 1) ? rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] : ple_eos_;
        std::memcpy(dst + state_n_ * sizeof(float) + ple_extra_off_, prev, (size_t) n_prev * sizeof(int32_t));
    }
    if (B.past) {
        const size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
        ck(cudaMemcpyAsync(dst + (size_t) (B.past - state_) * sizeof(float), B.past, n * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "save gdn state");
    }
    if (!B.gdn && B.idx_block > 0 && B.idx_raw_ring) {
        uint8_t* edst = dst + state_n_ * sizeof(float) + B.extra_off;
        const size_t row_b = (size_t) idx_dim_ * sizeof(float);
        const int tail = (int) (pos % B.idx_block);
        std::memset(edst, 0, (size_t) (B.idx_block - 1) * row_b);
        for (int k = 0; k < tail; ++k) {
            const int64_t p = pos - tail + k;
            const int slot = (int) (p & (kIdxRawRing - 1));
            ck(cudaMemcpyAsync(edst + (size_t) k * row_b, B.idx_raw_ring + (size_t) slot * idx_dim_, row_b,
                               cudaMemcpyDeviceToHost, cs(st_)), "save idx raw tail");
        }
    }
}

void Qwen4::load_extra(const uint8_t* src, int64_t pos) {
    if (has_ple_ && runs(ple_layer_)) {
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        std::memcpy(prev, src + ple_extra_off_, (size_t) n_prev * sizeof(int32_t));
        auto& rg = ple_ring_[(size_t) bound_];
        rg.fill(ple_eos_);
        for (int s = 0; s < n_prev; ++s)
            if (pos >= s + 1) rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] = prev[s];
    }
    bool copied = false;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.gdn || B.idx_block <= 0 || !B.idx_raw_ring) continue;
        const uint8_t* esrc = src + B.extra_off;
        const size_t row_b = (size_t) idx_dim_ * sizeof(float);
        const int tail = (int) (pos % B.idx_block);
        for (int k = 0; k < tail; ++k) {
            const int64_t p = pos - tail + k;
            const int slot = (int) (p & (kIdxRawRing - 1));
            h2d(B.idx_raw_ring + (size_t) slot * idx_dim_, esrc + (size_t) k * row_b, row_b);
            copied = true;
        }
    }
    if (copied) ck(cudaStreamSynchronize(cs(st_)), "load extra");
#if defined(STRATA_GPU_METAL)
    if (bound_ == mtp_chain_bound_) {
        mtp_chain_n_ = 0;
        mtp_chain_pos_ = -1;
        mtp_chain_bound_ = -1;
    }
#endif
    if (df2_) {
        if (!hybrid_df2_enabled() || df2_owner_seq_ == bound_ || df2_owner_seq_ < 0) {
            df2_->reset();
            df2_pending_pos0_ = 0;
            df2_pending_n_ = 0;
            df2_early_pos0_ = 0;
            df2_early_n_ = 0;
            df2_fused_pos0_ = 0;
            df2_fused_n_ = 0;
            df2_ring_dirty_ = false;
            df2_synced_pos_ = -1;
            df2_warm_tokens_ = 0;
            clear_fused_draft();
        }
    }
    if (basinkv_) {
        basinkv_->truncate_seq(bound_, (int32_t) pos, st_);
        return;
    }
    sync_hot_ring(pos);
}

void Qwen4::sync_hot_ring(int64_t pos) {
    const int ring = kv_ring();
    if (ring <= 0) return;
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "sync_hot_ring kv_stream");
    prefetched_il_ = -1;
    if (pos <= 0) return;
    cover(pos);
    const int64_t hot_lo = std::max<int64_t>(0, pos - ring);
    const int kv_stride = n_kv_ * head_dim_;
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        const int nb = kv_stride / 32;
        for (const Block& B : blocks_) {
            if (!B.h_k_q4) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                const int chunk = std::min(m, q4_stage_srows_);
                ck(cudaMemcpy(q4_stage_k_, (const uint8_t*) B.h_k_q4 + (size_t) r * q4_row,
                              (size_t) chunk * q4_row, cudaMemcpyHostToDevice), "sync_hot_ring k_q4");
                ck(cudaMemcpy(q4_stage_v_, (const uint8_t*) B.h_v_q4 + (size_t) r * q4_row,
                              (size_t) chunk * q4_row, cudaMemcpyHostToDevice), "sync_hot_ring v_q4");
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                r += chunk;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "sync_hot_ring unpack");
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        for (const Block& B : blocks_) {
            if (!B.k_codes || !B.h_k_codes) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                ck(cudaMemcpy((uint8_t*) B.k_codes + (size_t) p0 * crow, (const uint8_t*) B.h_k_codes + (size_t) r * crow,
                              (size_t) m * crow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.k_scales + (size_t) p0 * srow, (const uint8_t*) B.h_k_scales + (size_t) r * srow,
                              (size_t) m * srow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.v_codes + (size_t) p0 * crow, (const uint8_t*) B.h_v_codes + (size_t) r * crow,
                              (size_t) m * crow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.v_scales + (size_t) p0 * srow, (const uint8_t*) B.h_v_scales + (size_t) r * srow,
                              (size_t) m * srow, cudaMemcpyHostToDevice), "sync_hot_ring");
                r += m;
            }
        }
    } else {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        for (const Block& B : blocks_) {
            if (!B.keys || !B.h_keys) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                ck(cudaMemcpy((uint8_t*) B.keys + (size_t) p0 * row, (const uint8_t*) B.h_keys + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.vals + (size_t) p0 * row, (const uint8_t*) B.h_vals + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring");
                r += m;
            }
        }
    }
}

std::string Qwen4::row_format_tag() const {
    if (!basinkv_on()) return {};
    const BasinHostQuant hq = basinkv_ ? basinkv_->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
    const uint64_t seed = basinkv_ ? basinkv_->config().wht_seed : BasinKvConfig{}.wht_seed;
    std::string tag = "basinkv:packed:v1:" + std::string(basinkv_host_quant_name(hq)) + ":seed=" + std::to_string(seed);
    if (basinkv_qsa_on()) tag += ":qsa";
    return tag;
}

void Qwen4::prune_qsa_cow_orphans() {
    if (qsa_cow_snaps_.empty()) return;
    if (!basinkv_ || !basinkv_->is_paged()) {
        qsa_cow_snaps_.clear();
        return;
    }
    for (auto it = qsa_cow_snaps_.begin(); it != qsa_cow_snaps_.end();) {
        if (!basinkv_->has_prefix_cow(it->first)) it = qsa_cow_snaps_.erase(it);
        else ++it;
    }
}

bool Qwen4::supports_cow_prefix() const {
    return !next_ && basinkv_on() && basinkv_ && basinkv_->is_paged();
}

uint64_t Qwen4::capture_cow_prefix(int64_t prefix_len) {
    if (!supports_cow_prefix() || prefix_len <= 0) return 0;
    prune_qsa_cow_orphans();
    const uint64_t id = basinkv_->capture_prefix_cow(bound_, (int32_t) prefix_len, st_);
    if (id == 0 || !basinkv_qsa_on() || n_qsa_ <= 0 || idx_dim_ <= 0) return id;
    try {
        QsaCowSnapshot snap;
        snap.prefix_len = prefix_len;
        snap.layers.reserve((size_t) n_qsa_);
        bool copied = false;
        for (int il = 0; il < n_layer_; ++il) {
            const Block& B = blocks_[(size_t) il];
            if (!runs(il) || !layer_uses_basinkv_qsa(il) || !B.idx_pool) continue;
            const int64_t n_blocks = prefix_len / B.idx_block;
            QsaCowLayer layer;
            layer.il = il;
            layer.idx_block = B.idx_block;
            if (n_blocks > 0) {
                const size_t floats = (size_t) n_blocks * (size_t) idx_dim_;
                layer.pool.resize(floats);
                ck(cudaMemcpyAsync(layer.pool.data(), B.idx_pool, floats * sizeof(float),
                                   cudaMemcpyDeviceToHost, cs(st_)), "capture cow idx_pool");
                snap.bytes += floats * sizeof(float);
                copied = true;
            }
            snap.layers.push_back(std::move(layer));
        }
        if (copied) ck(cudaStreamSynchronize(cs(st_)), "capture cow idx_pool sync");
        qsa_cow_snaps_[id] = std::move(snap);
        return id;
    } catch (...) {
        basinkv_->release_prefix_cow(id, st_);
        throw;
    }
}

bool Qwen4::mount_cow_prefix(uint64_t snapshot_id, int64_t target_len) {
    if (!supports_cow_prefix() || snapshot_id == 0) return false;
    prune_qsa_cow_orphans();
    const bool need_qsa = basinkv_qsa_on() && n_qsa_ > 0 && idx_dim_ > 0;
    auto it = qsa_cow_snaps_.end();
    if (need_qsa) {
        it = qsa_cow_snaps_.find(snapshot_id);
        if (it == qsa_cow_snaps_.end()) return false;
    }
    if (!basinkv_->mount_prefix_cow(snapshot_id, bound_, (int32_t) target_len, st_)) {
        if (need_qsa) qsa_cow_snaps_.erase(snapshot_id);
        return false;
    }
    if (!need_qsa) return true;
    const QsaCowSnapshot& snap = it->second;
    const int64_t eff_len = (target_len >= 0) ? std::min(target_len, snap.prefix_len) : snap.prefix_len;
    if (eff_len > 0) {
        bool copied = false;
        for (const QsaCowLayer& layer : snap.layers) {
            if (layer.il < 0 || layer.il >= (int) blocks_.size()) continue;
            const Block& B = blocks_[(size_t) layer.il];
            if (!B.idx_pool || layer.idx_block <= 0) continue;
            const int64_t n_blocks = eff_len / layer.idx_block;
            const size_t floats = std::min((size_t) n_blocks * (size_t) idx_dim_, layer.pool.size());
            if (floats > 0) {
                ck(cudaMemcpyAsync(B.idx_pool, layer.pool.data(), floats * sizeof(float),
                                   cudaMemcpyHostToDevice, cs(st_)), "mount cow idx_pool");
                copied = true;
            }
        }
        if (copied) ck(cudaStreamSynchronize(cs(st_)), "mount cow idx_pool sync");
    }
    return true;
}

bool Qwen4::has_cow_prefix(uint64_t snapshot_id) const {
    if (!supports_cow_prefix() || !basinkv_->has_prefix_cow(snapshot_id)) return false;
    if (basinkv_qsa_on() && n_qsa_ > 0 && idx_dim_ > 0) {
        return qsa_cow_snaps_.find(snapshot_id) != qsa_cow_snaps_.end();
    }
    return true;
}

size_t Qwen4::cow_prefix_bytes(uint64_t snapshot_id) const {
    if (!supports_cow_prefix() || !basinkv_->has_prefix_cow(snapshot_id)) return 0u;
    size_t total = basinkv_->prefix_cow_index_bytes(snapshot_id);
    if (basinkv_qsa_on()) {
        auto it = qsa_cow_snaps_.find(snapshot_id);
        if (it != qsa_cow_snaps_.end()) total += it->second.bytes;
    }
    return total;
}

void Qwen4::release_cow_prefix(uint64_t snapshot_id) {
    if (snapshot_id != 0) qsa_cow_snaps_.erase(snapshot_id);
    if (basinkv_ && basinkv_->is_paged() && snapshot_id != 0) basinkv_->release_prefix_cow(snapshot_id, st_);
    prune_qsa_cow_orphans();
}

void Qwen4::ensure_step_headroom(const int* seqs, int n_seqs, int tokens_per_seq) {
    if (basinkv_ && basinkv_->is_paged()) {
        basinkv_->ensure_decode_headroom(seqs, n_seqs, tokens_per_seq, st_, /*allow_sync=*/true);
    }
    if (next_) next_->ensure_step_headroom(seqs, n_seqs, tokens_per_seq);
}

size_t Qwen4::card_row_bytes() const {
    if (basinkv_on()) {
        const BasinHostQuant hq = basinkv_ ? basinkv_->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        const size_t kv_b = (size_t) n_attn_ * basinkv_packed_row_bytes(n_kv_, head_dim_, hq);
        const size_t idx_b = basinkv_qsa_on() ? (size_t) n_qsa_ * (size_t) idx_dim_ * sizeof(float) : 0;
        return kv_b + idx_b;
    }
    size_t kv_b = 0;
    if (opt_.kv_format == KvFmt::kQ4_0)
        kv_b = (size_t) n_attn_ * 2 * (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    else if (opt_.kv_format == KvFmt::kQ8_0)
        kv_b = (size_t) n_attn_ * 2 * ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else
        kv_b = (size_t) n_attn_ * 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    // One idx_pool slot per row that ends an idx_block (DeepSeek4 pattern).
    const size_t idx_b = (size_t) n_qsa_ * (size_t) idx_dim_ * sizeof(float);
    return kv_b + idx_b;
}

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "save rows kv_stream");
    if (n == 0) return;

    const int ring = kv_ring();
    if (basinkv_on()) {
        if (!basinkv_) return;
        const size_t row = basinkv_->packed_row_bytes(), bytes = (size_t) n * row;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            const Block& B = blocks_[(size_t) il];
            if (B.basin_layer < 0) continue;
            if (il == n_layer_) basinkv_->pad_zeros_seq(bound_, B.basin_layer, (int32_t) (first + n), st_);
            basinkv_->export_rows_seq_packed(bound_, B.basin_layer, (int32_t) first, (int32_t) n, dst, st_);
            dst += bytes;
        }
        if (!basinkv_qsa_on()) return;
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        for (const Block& B : blocks_) {
            if (!B.k_q4 && !B.h_k_q4) continue;
            if (ring > 0) {
                std::memcpy(dst, (const uint8_t*) B.h_k_q4 + at, bytes); dst += bytes;
                std::memcpy(dst, (const uint8_t*) B.h_v_q4 + at, bytes); dst += bytes;
            } else {
                ck(cudaMemcpy(dst, (const uint8_t*) B.k_q4 + at, bytes, cudaMemcpyDeviceToHost), "save rows k_q4"); dst += bytes;
                ck(cudaMemcpy(dst, (const uint8_t*) B.v_q4 + at, bytes, cudaMemcpyDeviceToHost), "save rows v_q4"); dst += bytes;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t pc = kv_rs_ ? kv_rs_ : crow, ps = kv_rs_ ? kv_rs_ / 32 * sizeof(uint16_t) : srow;
        const size_t at_c = (size_t) first * pc, at_s = (size_t) first * ps;
        const auto save = [&](const void* cache, bool host, size_t at, size_t pitch, size_t width) {
            if (host) std::memcpy(dst, (const uint8_t*) cache + at, (size_t) n * width);
            else copy_rows(dst, width, (const uint8_t*) cache + at, pitch, width, (size_t) n, cudaMemcpyDeviceToHost, "save rows");
            dst += (size_t) n * width;
        };
        for (const Block& B : blocks_) {
            if (!B.k_codes) continue;
            const bool h = ring > 0;
            save(h ? (const void*) B.h_k_codes : (const void*) B.k_codes, h, at_c, pc, crow);
            save(h ? (const void*) B.h_k_scales : (const void*) B.k_scales, h, at_s, ps, srow);
            save(h ? (const void*) B.h_v_codes : (const void*) B.v_codes, h, at_c, pc, crow);
            save(h ? (const void*) B.h_v_scales : (const void*) B.v_scales, h, at_s, ps, srow);
        }
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        for (const Block& B : blocks_) {
            if (!B.keys) continue;
            if (ring > 0) {
                std::memcpy(dst, (const uint8_t*) B.h_keys + at, bytes); dst += bytes;
                std::memcpy(dst, (const uint8_t*) B.h_vals + at, bytes); dst += bytes;
            } else {
                ck(cudaMemcpy(dst, (const uint8_t*) B.keys + at, bytes, cudaMemcpyDeviceToHost), "save rows"); dst += bytes;
                ck(cudaMemcpy(dst, (const uint8_t*) B.vals + at, bytes, cudaMemcpyDeviceToHost), "save rows"); dst += bytes;
            }
        }
    }

    // Save QSA pooled indexer keys at the row index that completes each block.
    const size_t key_b = (size_t) idx_dim_ * sizeof(float);
    for (const Block& B : blocks_) {
        if (!B.idx_pool || B.idx_block <= 0) continue;
        const int64_t r = B.idx_block;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        std::memset(dst, 0, (size_t) n * key_b);
        if (b1 > b0) {
            ck(cudaMemcpy2D(dst + (size_t) (b0 * r + r - 1 - first) * key_b, (size_t) r * key_b,
                            (const uint8_t*) B.idx_pool + (size_t) b0 * key_b, key_b, key_b, (size_t) (b1 - b0),
                            cudaMemcpyDeviceToHost), "save idx_pool");
        }
        dst += (size_t) n * key_b;
    }
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "load rows kv_stream");
    prefetched_il_ = -1;
    if (n == 0) return;

    const int ring = kv_ring();
    if (basinkv_on()) {
        if (!basinkv_) return;
        const size_t row = basinkv_->packed_row_bytes();
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            const Block& B = blocks_[(size_t) il];
            if (B.basin_layer < 0) continue;
            if (il == n_layer_) basinkv_->pad_zeros_seq(bound_, B.basin_layer, (int32_t) first, st_);
            basinkv_->import_rows_seq_packed(bound_, B.basin_layer, src + sk, (int32_t) first, (int32_t) n, st_);
            src += all;
        }
        if (!basinkv_qsa_on()) return;
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const int kv_stride = n_kv_ * head_dim_;
        const int nb = kv_stride / 32;
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        const size_t sk = (size_t) (first - from) * q4_row, all = (size_t) count * q4_row;
        for (const Block& B : blocks_) {
            if (!B.k_q4 && !B.h_k_q4) continue;
            if (ring > 0) {
                std::memcpy((uint8_t*) B.h_k_q4 + at, src + sk, bytes); src += all;
                std::memcpy((uint8_t*) B.h_v_q4 + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpy((uint8_t*) B.k_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows k_q4");
                dequant_q4_to_q8(B.k_q4 + (size_t) first * nb, B.k_codes + (size_t) first * kv_stride,
                                 B.k_scales + (size_t) first * nb, kv_stride, (int) n, st_);
                src += all;
                ck(cudaMemcpy((uint8_t*) B.v_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows v_q4");
                dequant_q4_to_q8(B.v_q4 + (size_t) first * nb, B.v_codes + (size_t) first * kv_stride,
                                 B.v_scales + (size_t) first * nb, kv_stride, (int) n, st_);
                src += all;
            }
        }
        if (ring == 0) ck(cudaStreamSynchronize(cs(st_)), "load rows q4 unpack");
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t pc = kv_rs_ ? kv_rs_ : crow, ps = kv_rs_ ? kv_rs_ / 32 * sizeof(uint16_t) : srow;
        const size_t at_c = (size_t) first * pc, at_s = (size_t) first * ps;
        const auto load = [&](void* cache, bool host, size_t at, size_t pitch, size_t width) {
            if (host) std::memcpy((uint8_t*) cache + at, src + (size_t) (first - from) * width, (size_t) n * width);
            else copy_rows((uint8_t*) cache + at, pitch, src + (size_t) (first - from) * width, width, width,
                           (size_t) n, cudaMemcpyHostToDevice, "load rows");
            src += (size_t) count * width;
        };
        for (const Block& B : blocks_) {
            if (!B.k_codes) continue;
            const bool h = ring > 0;
            load(h ? (void*) B.h_k_codes : (void*) B.k_codes, h, at_c, pc, crow);
            load(h ? (void*) B.h_k_scales : (void*) B.k_scales, h, at_s, ps, srow);
            load(h ? (void*) B.h_v_codes : (void*) B.v_codes, h, at_c, pc, crow);
            load(h ? (void*) B.h_v_scales : (void*) B.v_scales, h, at_s, ps, srow);
        }
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const Block& B : blocks_) {
            if (!B.keys) continue;
            if (ring > 0) {
                std::memcpy((uint8_t*) B.h_keys + at, src + sk, bytes); src += all;
                std::memcpy((uint8_t*) B.h_vals + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpy((uint8_t*) B.keys + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows"); src += all;
                ck(cudaMemcpy((uint8_t*) B.vals + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows"); src += all;
            }
        }
    }

    const size_t key_b = (size_t) idx_dim_ * sizeof(float);
    for (const Block& B : blocks_) {
        if (!B.idx_pool || B.idx_block <= 0) continue;
        const int64_t r = B.idx_block;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        if (b1 > b0) {
            ck(cudaMemcpy2D((uint8_t*) B.idx_pool + (size_t) b0 * key_b, key_b,
                            src + (size_t) (b0 * r + r - 1 - from) * key_b, (size_t) r * key_b,
                            key_b, (size_t) (b1 - b0), cudaMemcpyHostToDevice), "load idx_pool");
        }
        src += (size_t) count * key_b;
    }
    if (ring > 0 && !basinkv_on()) sync_hot_ring(first + n);
}

}  // namespace strata::poly
