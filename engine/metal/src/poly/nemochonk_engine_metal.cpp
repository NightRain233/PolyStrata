// metal/src/poly/nemochonk_engine_metal.cpp - Native Apple Silicon Metal 4 engine implementation for NemoChonk.
#include "nemochonk.hpp"

#include "cpu_experts.hpp"
#include "dense_a10.hpp"
#include "hw_topo.hpp"
#include "moe_mpp.hpp"
#include "nemochonk_metal.hpp"
#include "phase_prof.hpp"
#include "quantized.hpp"
#include "qwen4_ple_mtp.hpp"
#include "repack.hpp"
#include "router_a10.hpp"
#include "runtime.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

namespace {
constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr uint32_t kTypeMXFP4 = 39u;
constexpr int kHc = 3;

int64_t arr_at(const MetaValue* v, int il, const char* what) {
    if (!v) throw std::runtime_error(std::string("nemochonk: no ") + what);
    if (v->type == MetaType::ARRAY) {
        if ((size_t) il >= v->items.size())
            throw std::runtime_error(std::string("nemochonk: ") + what + " ends before layer " + std::to_string(il));
        return (int64_t) v->items[(size_t) il].u;
    }
    return (int64_t) v->u;
}

bool sparse_down_env_on() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_NEMO_SPARSE_DOWN");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool mpp_up_env_on() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_NEMO_MPP_UP");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool ro_verify_env_on() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_NEMO_RO_VERIFY");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool mtp_chain_env_on() noexcept {
    const char* v = std::getenv("STRATA_METAL_NEMO_MTP_CHAIN");
    return !(v && v[0] == '0');
}

int mtp_chain_k_env() noexcept {
    const char* v = std::getenv("STRATA_METAL_MTP_CHAIN_K");
    if (v && *v) return std::clamp(std::atoi(v), 1, 7);
    return 3;
}

bool draft_screen_env_on() noexcept {
    const char* v = std::getenv("STRATA_METAL_NEMO_DRAFT_SCREEN");
    return !(v && v[0] == '0');
}

bool float_mat(uint32_t t) noexcept { return t == kTypeF32 || t == kTypeBF16; }

struct MatOut {
    const Dev* w;
    float* y;
};
}  // namespace

struct Nemochonk::MetalState {
    uint32_t* head_done = nullptr;                 // [max(1, gdp_heads)]
    nemochonk_metal::NemoMoeGroup* moe_grp = nullptr;
    int32_t* route_ids = nullptr;                  // [max_routes]
    float* route_w = nullptr;                      // [max_routes]
    float* mid_f32 = nullptr;                      // [max_routes * n_ff_expert]
    uint32_t* nz_mask = nullptr;                   // [max_routes * (n_ff_expert / 32)]
    float* exp_out = nullptr;                      // [max_routes * latent]
    float* cpu_lat = nullptr;                      // [max_rows * latent]
    void* xh_main = nullptr;                       // FP16 [max_a10_rows * widest_embd]
    void* xh_short = nullptr;                      // FP16 [max_a10_rows * n_embd]
    void* xh_lat = nullptr;                        // FP16 [max_a10_rows * latent]
    void* xh_hid = nullptr;                        // FP16 [max_a10_rows * widest_ff]
    void* xq_short = nullptr;                      // Q8_1 [max_small_rows * n_embd]
    void* xq_lat = nullptr;                        // Q8_1 [max_small_rows * latent]
    void* xq_hid = nullptr;                        // Q8_1 [max_small_rows * widest_ff]
    void* dec_hid_q8 = nullptr;                    // Q8_1 [max_q8_routes * n_ff_expert]
    float* att_part = nullptr;                     // [max_split_rows * n_head * 32 * (head_dim + 2)]

    int max_routes = 0;
    int max_q8_routes = 0;
    size_t mid_f32_floats = 0;
    int max_a10_rows = 32;
    int max_small_rows = 64;
    int max_split_rows = 16;

    // Per-layer indirect slot tables & MXFP4 tile16 (up) / tile256 or tile32 (down) repack tracking
    std::vector<void**> layer_slots;               // [layers_.size()], each n_expert_ pointers in GPU buf
    std::vector<std::vector<void*>> synced_slots;  // last uploaded L.slot pointers per layer
    std::vector<bool> up_tiled;                    // true iff all cached up slots in layer il hold 16-row uint4 tiles
    std::vector<std::vector<void*>> tiled_up_ptrs; // exact up pointers already repacked in-place
    std::vector<bool> down_tiled;                  // true iff all cached down slots in layer il hold repacked tiles
    std::vector<bool> down_tile256;                // true iff down slots use 256-row 128B Apple-L2 cacheline-exact sparse tiles
    std::vector<std::vector<void*>> tiled_ptrs;    // exact down pointers already repacked in-place

    // Deferred trailing hc3_write fused into next layer's hc3_pre_norm inside whole_rec_!
    struct PendingHc3 {
        const float* mix = nullptr;
        const float* ww = nullptr;
        const float* upd = nullptr;
        const float* extra = nullptr;
    } pending_hc3;

    // Track output.weight / d_proj_ TileQ8_0_K8 registration so metal_destroy() unregisters cleanly before ~Engine() frees them.
    const void* output_k8_ptr = nullptr;
    size_t output_k8_bytes = 0;
    const void* dproj_k8_ptr = nullptr;
    size_t dproj_k8_bytes = 0;

    // Read-only GDP verification stash (zero snapshot writes, 1-dispatch commit_ro_verify!)
    float* gdp_ro_buf = nullptr;
    nemochonk_metal::NemoGdpCommitLayer* gdp_ro_layers = nullptr;
    std::vector<int> gdp_layer_to_ro_idx;  // [blocks_.size()], -1 if not GDP
    int gdp_ro_count = 0;
    int gdp_ro_max_rows = 0;
    size_t gdp_ro_row_stride = 0;
    bool in_keep_replay = false;

    // Single-graph GPU-chained MTP state (zero intermediate CPU syncs!)
    int32_t* d_mtp_tok = nullptr;
    Likeliest* d_mtp_block = nullptr;
    long long* d_mtp_at = nullptr;
    std::map<std::vector<int>, void*> mtp_chain_graphs;
    int mtp_chain_n = 0;
    int64_t mtp_chain_pos = -1;
    int mtp_chain_bound = -1;
    bool mtp_chain_rec = false;

    // 2-bit shortlist + exact top-64 TileQ8_0_K8/Q8_0 rescore draft LM head (100% T=0 lossless)
    void* head_screen = nullptr;
    void* head_screen_cand = nullptr;
    void* head_screen_part = nullptr;
    int head_screen_rows = 0;
    bool head_screen_is_k8 = false;
    bool head_screen_picked = false;
    bool mixer_proj_done = false;

    // Reusable host buffers for hybrid (!all_cached) routing
    std::vector<int32_t> hyb_ids;
    std::vector<float> hyb_w, hyb_tmp;
    std::vector<CpuExpert> hyb_cpu;
    std::vector<int32_t> hyb_g_tok, hyb_g_k, hyb_g_exp;
    std::vector<float> hyb_g_w;
};

void Nemochonk::metal_drop_recordings() {
    if (!ms_) return;
    for (auto& kv : ms_->mtp_chain_graphs) {
        if (kv.second) cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(kv.second));
    }
    ms_->mtp_chain_graphs.clear();
    ms_->mtp_chain_n = 0;
    ms_->mtp_chain_pos = -1;
    ms_->mtp_chain_bound = -1;
}

void Nemochonk::metal_destroy() {
    if (ms_) {
        metal_drop_recordings();
        if (ms_->output_k8_ptr && ms_->output_k8_bytes > 0) {
            metal_planar_pack_unregister_range(ms_->output_k8_ptr, ms_->output_k8_bytes);
            ms_->output_k8_ptr = nullptr;
            ms_->output_k8_bytes = 0;
        }
        if (ms_->dproj_k8_ptr && ms_->dproj_k8_bytes > 0) {
            metal_planar_pack_unregister_range(ms_->dproj_k8_ptr, ms_->dproj_k8_bytes);
            ms_->dproj_k8_ptr = nullptr;
            ms_->dproj_k8_bytes = 0;
        }
    }
    delete ms_;
    ms_ = nullptr;
}

void Nemochonk::metal_load_geometry() {
    load_shape();
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("nemochonk: unsupported model: ") + what);
    };
    const MetaValue* rbs = meta_in(*gg_, "router_bias_space");
    need(rbs && rbs->type == MetaType::STRING && (rbs->s == "score" || rbs->s == "logit"),
         "router_bias_space is not score or logit");
    router_bias_on_logits_ = rbs->s == "logit";
    need(!router_bias_on_logits_, "router_bias_space=logit is not supported yet");
    need(shape_i("hyper_connection.count") == kHc, "hyper_connection.count is not 3");
    need(shape_i("expert_gating_func") == 2, "the expert gate is not sigmoid");
    need(shape_i("expert_shared_count") == 1, "expert_shared_count is not 1");
    need(shape_i("moe_latent_size") > 0 && shape_i("moe_latent_size") % 32 == 0, "bad moe_latent_size");
    latent_ = shape_i("moe_latent_size");
    w_scale_ = shape_f("expert_weights_scale");
    w_norm_ = shape_i("expert_weights_norm") != 0;
    const MetaValue* ff = meta_in(*gg_, "feed_forward_length");
    const MetaValue* kv = meta_in(*gg_, "attention.head_count_kv");
    const MetaValue* ef = meta_in(*gg_, "expert_feed_forward_length");
    need(ff && kv && ef, "missing per-layer geometry arrays");
    n_ff_ = 0;
    n_ff_expert_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int64_t dff = arr_at(ff, il, "feed_forward_length");
        const int64_t eff = arr_at(ef, il, "expert_feed_forward_length");
        n_ff_ = std::max(n_ff_, (int) dff);
        if (eff > 0) {
            if (n_ff_expert_ != 0 && n_ff_expert_ != (int) eff)
                need(false, "layers use different expert_feed_forward_length values");
            n_ff_expert_ = (int) eff;
        }
    }
    n_ff_exp_ = n_ff_expert_;
    int n_dense = 0, n_moe = 0;
    for (int il = 0; il < n_layer_; ++il) {
        if (arr_at(ef, il, "expert_feed_forward_length") > 0) ++n_moe;
        else if (arr_at(ff, il, "feed_forward_length") > 0) ++n_dense;
    }
    if (const MetaValue* se = meta_in(*gg_, "expert_shared_feed_forward_length"))
        n_ff_shexp_ = (int) (se->type == MetaType::ARRAY ? se->items[0].u : se->u);
    else
        n_ff_shexp_ = n_ff_exp_;
    need((n_dense == 0 || n_ff_ > 0) && (n_moe == 0 || (n_ff_expert_ > 0 && n_ff_shexp_ > 0)),
         "bad FFN widths");

    n_head_attn_ = shape_i("attention.head_count");
    n_kv_attn_ = 1;
    head_dim_ = shape_i("attention.key_length");
    need(shape_i("attention.value_length") == head_dim_, "value and key widths differ");
    need(n_head_attn_ > 0 && n_head_attn_ <= 16 && head_dim_ > 0 && head_dim_ % 32 == 0 && head_dim_ <= 256,
         "bad attention geometry");
    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");
    idx_norm_eps_ = shape_f("attention.layer_norm_epsilon");
    need(idx_heads_ > 0 && idx_heads_ <= 32 && idx_dim_ == 128 && idx_top_k_ > 0,
         "bad indexer geometry (needs 128-value keys and up to 32 heads)");

    gdp_heads_ = shape_i("ssm.group_count");
    gdp_dim_ = shape_i("ssm.state_size");
    const int time_rank = shape_i("ssm.time_step_rank");
    const int inner = shape_i("ssm.inner_size");
    need(gdp_heads_ > 0 && time_rank == gdp_heads_ && inner % gdp_heads_ == 0, "bad GDP geometry");
    gdp_v_dim_ = inner / gdp_heads_;
    gdp_r_ = 3;
    need(gdp_dim_ % 32 == 0 && gdp_dim_ <= 256 && gdp_v_dim_ > 0 && gdp_v_dim_ % 32 == 0, "bad GDP dims");
    need(gdp_dim_ == 32 || gdp_dim_ == 64 || gdp_dim_ == 128 || gdp_dim_ == 256, "GDP state_size is not 32/64/128/256");
    need(n_used_ <= 32, "expert_used_count over 32 is not supported");
    need(n_expert_ <= nemochonk_metal::kNemoMaxExperts, "expert_count over 512 is not supported on Metal");
    need(shape_i("ssm.conv_kernel") == 4, "ssm.conv_kernel is not 4");
    gdp_channels_ = gdp_heads_ * (gdp_dim_ + gdp_r_ * (gdp_dim_ + gdp_v_dim_));
    need(gdp_channels_ > 0, "bad GDP conv geometry");

    mixer_of_.assign((size_t) n_layer_, Mixer::kNone);
    ffn_of_.assign((size_t) n_layer_, Ffn::kNone);
    n_gdp_ = n_attn_ = 0;
    n_moe_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int64_t k = arr_at(kv, il, "attention.head_count_kv");
        need(k == 0 || k == 1, "attention.head_count_kv is neither 0 (GDP) nor 1 (attention)");
        mixer_of_[(size_t) il] = k == 0 ? Mixer::kGdp : Mixer::kAttn;
        if (k == 0) ++n_gdp_;
        else ++n_attn_;
        const int64_t dff = arr_at(ff, il, "feed_forward_length");
        const int64_t eff = arr_at(ef, il, "expert_feed_forward_length");
        if (eff > 0) {
            ffn_of_[(size_t) il] = Ffn::kMoe;
            ++n_moe_;
        } else if (dff > 0) {
            ffn_of_[(size_t) il] = Ffn::kDense;
        } else {
            ffn_of_[(size_t) il] = Ffn::kNone;
        }
    }
    need(n_gdp_ > 0, "no GDP layers");
    if (draft_) {
        mixer_of_.push_back(Mixer::kAttn);
        ffn_of_.push_back(Ffn::kMoe);
        ++n_attn_;
        ++n_moe_;
    }
    has_attn_ = n_attn_ > 0;

    const size_t gdp_conv_floats = (size_t) 3 * (size_t) gdp_channels_;
    const size_t gdp_state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
    rec_n_calc_ = (size_t) n_gdp_ * (gdp_conv_floats + gdp_state_floats);

    if (opt_.kv_resident > 0) throw std::runtime_error("nemochonk: --kv-resident is not supported yet");
    if (basinkv_on()) throw std::runtime_error("nemochonk Metal: --basinkv is not supported yet");
    need(opt_.kv_format == KvFmt::kAuto || opt_.kv_format == KvFmt::kFp16 || opt_.kv_format == KvFmt::kQ8_0,
         "--kv other than fp16 or q8_0");
    kv_q8_ = (opt_.kv_format == KvFmt::kQ8_0);
    if (!ms_) ms_ = new MetalState();
}

void Nemochonk::metal_load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    B.mixer = mixer_of_[(size_t) il];
    B.ffn = ffn_of_[(size_t) il];
    const bool is_draft = il == n_layer_;

    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) {
        return upload(tensor(il, n), blk(il, n), a, b, kF32);
    };
    auto mat = [&](const char* n, int64_t a, int64_t b) {
        return upload(tensor(il, n), blk(il, n), a, b, kAnyMat);
    };

    if (!next_ && !hc_head_read_.p)
        hc_head_read_ = upload(gg_->find("hc_head_read.weight"), "hc_head_read.weight", kHc, 1, kF32);
    L.attn_norm = f32("attn_norm.weight", n_embd_);
    if (!is_draft) {
        B.hc_attn_read = f32("hc_attn_read.weight", kHc, 1);
        B.hc_attn_write = f32("hc_attn_write.weight", kHc, 1);
        B.hc_attn_mix = f32("hc_attn_mix.weight", kHc, kHc);
    }
    if (B.ffn != Ffn::kNone) {
        L.ffn_norm = f32("ffn_norm.weight", n_embd_);
        if (!is_draft) {
            B.hc_ffn_read = f32("hc_ffn_read.weight", kHc, 1);
            B.hc_ffn_write = f32("hc_ffn_write.weight", kHc, 1);
            B.hc_ffn_mix = f32("hc_ffn_mix.weight", kHc, kHc);
        }
    }

    if (B.mixer == Mixer::kGdp) {
        const int64_t hd = (int64_t) gdp_heads_ * gdp_dim_;
        const int64_t hv = (int64_t) gdp_heads_ * gdp_v_dim_;
        const int64_t rd = hd * gdp_r_, rv = hv * gdp_r_;
        B.wq = mat("attn_q.weight", n_embd_, hd);
        B.wk = mat("attn_k.weight", n_embd_, rd);
        B.wv = mat("attn_v.weight", n_embd_, rv);
        B.wg = mat("attn_gate.weight", n_embd_, hv);
        B.wo = mat("attn_output.weight", hv, n_embd_);
        B.conv1d = f32("ssm_conv1d.weight", 4, gdp_channels_);
        B.alpha = mat("ssm_alpha.weight", n_embd_, gdp_heads_);
        B.beta = mat("ssm_beta.weight", n_embd_, (int64_t) gdp_heads_ * gdp_r_);
        B.ssm_a = f32("ssm_a.weight", gdp_heads_, 1);
        B.ssm_dt = f32("ssm_dt.bias", gdp_heads_, 1);
        B.ssm_norm = f32("ssm_norm.weight", hv, 1);
    } else if (B.mixer == Mixer::kAttn) {
        B.wq_a = mat("attn_q.weight", n_embd_, (int64_t) n_head_attn_ * head_dim_);
        B.wk_a = mat("attn_k.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wv_a = mat("attn_v.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wo_a = mat("attn_output.weight", (int64_t) n_head_attn_ * head_dim_, n_embd_);
        B.idx_k = mat("indexer.attn_k.weight", n_embd_, idx_dim_);
        B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_, 1);
        B.idx_k_norm_b = f32("indexer.k_norm.bias", idx_dim_, 1);
        B.idx_q_b = mat("indexer.attn_q_b.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
        B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
        B.idx_q_norm = f32("indexer.q_norm.weight", n_embd_, 1);
        B.idx_q_norm_b = f32("indexer.q_norm.bias", n_embd_, 1);
    }

    if (B.ffn == Ffn::kDense) {
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
    } else if (B.ffn == Ffn::kMoe) {
        B.ffn_pre_exp_norm = f32("ffn_pre_exp_norm.weight", n_embd_);
        if (!is_draft) B.hc_moe_read = f32("hc_moe_read.weight", kHc, 1);
        B.routed_norm = f32("ffn_routed_norm.weight", latent_, 1);
        B.latent_down = mat("ffn_latent_down.weight", n_embd_, latent_);
        B.latent_up = mat("ffn_latent_up.weight", latent_, n_embd_);
        if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
            if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
                throw std::runtime_error(blk(il, "exp_probs_b.bias") + " is " + shape_of(*b) +
                                         ", expected F32 [" + std::to_string(n_expert_) + "]");
            home(*b).payload(*b);
            B.probs_b.resize((size_t) n_expert_);
            std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
            B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
        } else {
            B.probs_b.assign((size_t) n_expert_, 0.f);
        }
        L.exp_embd = latent_;
        L.ungated = true;
        L.sqrelu = true;
        load_moe(il, true);
    }
}

void Nemochonk::metal_sync_layer_slots(int il) {
    if (!ms_ || il < 0 || (size_t) il >= layers_.size()) return;
    Layer& L = layers_[(size_t) il];
    if (!L.moe_cache || n_expert_ <= 0) return;

    if (ms_->layer_slots.size() < layers_.size()) {
        ms_->layer_slots.resize(layers_.size(), nullptr);
        ms_->synced_slots.resize(layers_.size());
        ms_->up_tiled.resize(layers_.size(), false);
        ms_->tiled_up_ptrs.resize(layers_.size());
        ms_->down_tiled.resize(layers_.size(), false);
        ms_->down_tile256.resize(layers_.size(), false);
        ms_->tiled_ptrs.resize(layers_.size());
    }
    if (!ms_->layer_slots[(size_t) il]) {
        ms_->layer_slots[(size_t) il] = (void**) dmalloc((size_t) n_expert_ * sizeof(void*), "nemo metal slots");
    }

    auto& synced = ms_->synced_slots[(size_t) il];
    bool changed = (synced.size() != (size_t) n_expert_);
    for (int e = 0; !changed && e < n_expert_; ++e) {
        if (synced[(size_t) e] != (void*) L.slot[(size_t) e]) changed = true;
    }

    const bool want_tile = all_cached() && sparse_down_env_on() && L.gu_type == kTypeMXFP4 &&
                           L.d_type == kTypeMXFP4 && (latent_ % 32 == 0) && (n_ff_expert_ % 32 == 0);
    const bool want_t256 = want_tile && (latent_ % 256 == 0);

    if (changed) {
        synced.resize((size_t) n_expert_);
        for (int e = 0; e < n_expert_; ++e) synced[(size_t) e] = (void*) L.slot[(size_t) e];
        h2d(ms_->layer_slots[(size_t) il], synced.data(), (size_t) n_expert_ * sizeof(void*));
        gpu::metal::register_indirect(ms_->layer_slots[(size_t) il],
                                      reinterpret_cast<const void* const*>(synced.data()),
                                      (size_t) n_expert_);
    }

    if (want_tile) {
        // 1) In-place 16-row 128-bit aligned Tile16 repack for MXFP4 up weights (0 permanent extra bytes)
        {
            auto& ut = ms_->tiled_up_ptrs[(size_t) il];
            if (ut.size() != (size_t) n_expert_) ut.assign((size_t) n_expert_, nullptr);
            bool any_up = false, all_up_new = true;
            for (int e = 0; e < n_expert_; ++e) {
                void* up_p = L.slot[(size_t) e];
                if (!up_p) { all_up_new = false; continue; }
                if (ut[(size_t) e] != up_p) any_up = true;
                else all_up_new = false;
            }
            if (any_up) {
                sync_st("nemo up tile16 pre-repack");
                const int batch_sz = all_up_new ? std::min(n_expert_, 64) : 1;
                void* bounce = nullptr;
                const size_t bounce_bytes = (size_t) batch_sz * L.gu_bytes;
                if (batch_sz > 1 && cudaMalloc(&bounce, bounce_bytes) == cudaSuccess) {
                    try {
                        const void* const* slot_tab = ms_->layer_slots[(size_t) il];
                        for (int e0 = 0; e0 < n_expert_; e0 += batch_sz) {
                            const int cnt = std::min(batch_sz, n_expert_ - e0);
                            nemochonk_metal::repack_mxfp4_up_tile16_batch(
                                slot_tab, bounce, 0u, L.gu_bytes, e0, cnt, n_ff_expert_, latent_, st_);
                            for (int k = 0; k < cnt; ++k) ut[(size_t) (e0 + k)] = L.slot[(size_t) (e0 + k)];
                        }
                        sync_st("nemo up tile16 post-repack batch");
                    } catch (...) {
                        (void) cudaFree(bounce);
                        throw;
                    }
                    (void) cudaFree(bounce);
                } else {
                    if (bounce) (void) cudaFree(bounce);
                    bounce = nullptr;
                    ck(cudaMalloc(&bounce, L.gu_bytes), "nemo up repack bounce");
                    try {
                        for (int e = 0; e < n_expert_; ++e) {
                            void* up_p = L.slot[(size_t) e];
                            if (!up_p || ut[(size_t) e] == up_p) continue;
                            ck(cudaMemcpyAsync(bounce, up_p, L.gu_bytes, cudaMemcpyDeviceToDevice, cs(st_)), "nemo up repack copy");
                            nemochonk_metal::repack_mxfp4_up_tile16(bounce, up_p, n_ff_expert_, latent_, st_);
                            ut[(size_t) e] = up_p;
                        }
                        sync_st("nemo up tile16 post-repack");
                    } catch (...) {
                        (void) cudaFree(bounce);
                        throw;
                    }
                    (void) cudaFree(bounce);
                }
            }
            ms_->up_tiled[(size_t) il] = true;
        }

        // 2) In-place Tile256 (128 B Apple-L2 cacheline-exact sparse) or Tile32 repack for MXFP4 down weights
        auto& tiled = ms_->tiled_ptrs[(size_t) il];
        if (tiled.size() != (size_t) n_expert_) tiled.assign((size_t) n_expert_, nullptr);
        bool any_todo = false;
        for (int e = 0; e < n_expert_; ++e) {
            void* dp = L.slot[(size_t) e] ? (void*) (L.slot[(size_t) e] + L.gu2()) : nullptr;
            if (dp && tiled[(size_t) e] != dp) { any_todo = true; break; }
        }
        if (any_todo) {
            sync_st("nemo down tile pre-repack");
            bool all_unpacked = true;
            for (int e = 0; e < n_expert_; ++e) {
                void* dp = L.slot[(size_t) e] ? (void*) (L.slot[(size_t) e] + L.gu2()) : nullptr;
                if (!dp || tiled[(size_t) e] == dp) { all_unpacked = false; break; }
            }
            const int batch_sz = all_unpacked ? std::min(n_expert_, 64) : 1;
            void* bounce = nullptr;
            const size_t bounce_bytes = (size_t) batch_sz * L.d_bytes;
            if (batch_sz > 1 && cudaMalloc(&bounce, bounce_bytes) == cudaSuccess) {
                try {
                    const void* const* slot_tab = ms_->layer_slots[(size_t) il];
                    for (int e0 = 0; e0 < n_expert_; e0 += batch_sz) {
                        const int cnt = std::min(batch_sz, n_expert_ - e0);
                        if (want_t256) {
                            nemochonk_metal::repack_mxfp4_down_tile256_batch(
                                slot_tab, bounce, L.gu2(), L.d_bytes, e0, cnt, latent_, n_ff_expert_, st_);
                        } else {
                            nemochonk_metal::repack_mxfp4_down_tile32_batch(
                                slot_tab, bounce, L.gu2(), L.d_bytes, e0, cnt, latent_, n_ff_expert_, st_);
                        }
                        for (int k = 0; k < cnt; ++k) {
                            tiled[(size_t) (e0 + k)] = (void*) (L.slot[(size_t) (e0 + k)] + L.gu2());
                        }
                    }
                    sync_st("nemo down tile post-repack batch");
                } catch (...) {
                    (void) cudaFree(bounce);
                    throw;
                }
                (void) cudaFree(bounce);
            } else {
                if (bounce) (void) cudaFree(bounce);
                bounce = nullptr;
                ck(cudaMalloc(&bounce, L.d_bytes), "nemo repack bounce");
                try {
                    for (int e = 0; e < n_expert_; ++e) {
                        void* dp = L.slot[(size_t) e] ? (void*) (L.slot[(size_t) e] + L.gu2()) : nullptr;
                        if (!dp || tiled[(size_t) e] == dp) continue;
                        ck(cudaMemcpyAsync(bounce, dp, L.d_bytes, cudaMemcpyDeviceToDevice, cs(st_)), "nemo repack copy");
                        if (want_t256) {
                            nemochonk_metal::repack_mxfp4_down_tile256(bounce, dp, latent_, n_ff_expert_, st_);
                        } else {
                            nemochonk_metal::repack_mxfp4_down_tile32(bounce, dp, latent_, n_ff_expert_, st_);
                        }
                        tiled[(size_t) e] = dp;
                    }
                    sync_st("nemo down tile post-repack");
                } catch (...) {
                    (void) cudaFree(bounce);
                    throw;
                }
                (void) cudaFree(bounce);
            }
        }
        ms_->down_tiled[(size_t) il] = true;
        ms_->down_tile256[(size_t) il] = want_t256;
    } else {
        ms_->up_tiled[(size_t) il] = false;
        ms_->down_tiled[(size_t) il] = false;
        ms_->down_tile256[(size_t) il] = false;
    }
}

void Nemochonk::metal_on_loaded() {
    for (Layer& L : layers_) {
        L.moe = false;
        L.fixed = true;
    }
    nemochonk_metal::warm_pipelines();
    if (metal_dense_a10_enabled() || metal_dense_simt_k8_standalone_enabled()) warm_dense_a10_pipelines();
    if (metal_router_a10_enabled()) warm_router_a10_pipelines();

    // 0-extra-byte in-place TileQ8_0_K8 repack for all eligible Q8_0 dense matrices & output.weight (128-bit coalesced!).
    if (opt_.metal_optimize && !metal_planar_q8_k8_explicit_off() &&
        metal_planar_q8_k8_env_allowed(opt_.metal_optimize, !opt_.dense_requant.empty(), false) &&
        metal_planar_q8_k8_mode() >= kPlanarQ8K8Dense &&
        (metal_dense_a10_enabled() || metal_dense_simt_k8_standalone_enabled() ||
         metal_planar_q8_k8_explicit_on())) {
        sync_st("nemo q8_k8 pre-repack");
        int n_k8 = 0;
        size_t k8_bytes = 0;
        // When Apple10 INT8 dense prefill is active (default on apple10-64g+), Mmq::mul uses 1 B/weight
        // w_i8 <= 64 MiB so 3072x12288 dense FFN matrices (36 MiB INT8) repack cleanly to TileQ8_0_K8 too!
        const bool i8_prefill_safe = metal_detail::hw_topo().is_apple10 &&
                                     metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp &&
                                     metal_detail::coop_k4() &&
                                     metal_detail::metal_tier_defaults_now().prefill_a10 &&
                                     (metal_dense_a10_enabled() || metal_dense_simt_k8_standalone_enabled()) &&
                                     !std::getenv("STRATA_METAL_PREFILL_A10") &&
                                     !std::getenv("STRATA_METAL_DENSE_I8");
        const uint64_t dq_bpe = i8_prefill_safe ? 1ULL : 2ULL;
        auto can_k8 = [dq_bpe](const Dev& d, bool check_dq_cap) -> bool {
            if (!d.p || d.type != 8u || d.scale != 1.0f || d.n_in < 512) return false;
            if (!metal_planar_q8_k8_eligible(d.p, d.n_in, d.n_out)) return false;
            if (check_dq_cap && uint64_t(d.n_in) * uint64_t(d.n_out) * dq_bpe > (64ULL << 20)) return false;
            return metal_planar_pack_query(d.p) == PlanarPackFormat::None;
        };
        auto do_k8 = [&](const Dev& d) -> size_t {
            const size_t b = size_t(d.n_out) * size_t(d.n_in / 256) * 272ULL;
            repack_q8_0_to_k8_inplace_gpu(const_cast<void*>(d.p), d.n_in, d.n_out, st_);
            metal_planar_pack_register(d.p, b, PlanarPackFormat::Q8_0_K8, d.n_in, d.n_out);
            ++n_k8;
            k8_bytes += b;
            return b;
        };
        auto repack_grp = [&](std::initializer_list<const Dev*> grp) {
            int cnt = 0;
            int64_t sum_no = 0;
            for (const Dev* d : grp) {
                if (!d || !d->p || d->type != 8u) continue;
                ++cnt;
                sum_no += d->n_out;
                if (!can_k8(*d, true)) return;
            }
            if (cnt == 0 || sum_no < 256) return;
            for (const Dev* d : grp) {
                if (d && d->p && d->type == 8u) do_k8(*d);
            }
        };
        for (size_t il = 0; il < blocks_.size(); ++il) {
            if (!runs((int) il)) continue;
            const Block& B = blocks_[il];
            const Layer& L = layers_[il];
            if (B.mixer == Mixer::kGdp) {
                repack_grp({&B.wq, &B.wk, &B.wv, &B.wg, &B.alpha, &B.beta});
                repack_grp({&B.wo});
            } else if (B.mixer == Mixer::kAttn) {
                repack_grp({&B.wq_a, &B.wk_a, &B.wv_a, &B.idx_k, &B.idx_proj});
                repack_grp({&B.idx_q_b});
                repack_grp({&B.wo_a});
            }
            if (B.ffn == Ffn::kDense) {
                repack_grp({&B.ffn_up});
                repack_grp({&B.ffn_down});
            } else if (B.ffn == Ffn::kMoe) {
                repack_grp({&B.latent_down});
                repack_grp({&B.latent_up});
                repack_grp({&L.sh_up});
                repack_grp({&L.sh_down});
            }
        }
        // Also repack output.weight (skip >64 MiB FP16 when INT8 prefill is unavailable) and draft d_proj_!
        if (!next_ && can_k8(output_, /*check_dq_cap=*/!i8_prefill_safe)) {
            const size_t hb = do_k8(output_);
            ms_->output_k8_ptr = output_.p;
            ms_->output_k8_bytes = hb;
        }
        if (draft_ && can_k8(d_proj_, true)) {
            const size_t db = do_k8(d_proj_);
            ms_->dproj_k8_ptr = d_proj_.p;
            ms_->dproj_k8_bytes = db;
        }
        sync_st("nemo q8_k8 post-repack");
        if (n_k8 > 0) {
            std::fprintf(stderr, "strata-poly: Nemochonk %s: repacked %d Q8_0 matrices -> TileQ8_0_K8 (%.1f MiB, 0 extra B)\n",
                         nemochonk_metal::mpp_ready() ? "Metal 4" : "Metal",
                         n_k8, double(k8_bytes) / 1048576.0);
        }
    }

    // Build 2-bit shortlist LM head for BOTH greedy plain/window picks AND draft MTP-3
    // (100% T=0 lossless via exact top-64 TileQ8_0_K8 / Q8_0 rescore; target output.weight untouched!).
    if (!next_ && opt_.metal_optimize && all_cached() && draft_screen_env_on() &&
        output_.p && output_.type == 8u && (n_embd_ % 256) == 0 && n_embd_ <= 4096) {
        const int nr_head = output_.n_out;
        if (nr_head >= 32768 && !ms_->head_screen) {
            const size_t sb = nemochonk_metal::head_screen_bytes(n_embd_, nr_head);
            const size_t cb = nemochonk_metal::head_screen_cand_bytes(nr_head, nemochonk_metal::kNemoHeadScreenMaxBatch);
            const size_t pb = nemochonk_metal::head_screen_part_bytes(nr_head, nemochonk_metal::kNemoHeadScreenMaxBatch);
            const bool is_k8 = (ms_->output_k8_ptr == output_.p);
            ms_->head_screen = dmalloc(sb, "nemo head 2bit");
            ms_->head_screen_cand = dmalloc(cb, "nemo head cand");
            ms_->head_screen_part = dmalloc(pb, "nemo head part");
            ms_->head_screen_rows = nr_head;
            ms_->head_screen_is_k8 = is_k8;
            nemochonk_metal::pack_head_2bit_q8(output_.p, ms_->head_screen, n_embd_, nr_head, is_k8, st_);
            sync_st("nemo head 2bit pack");
            std::fprintf(stderr, "strata-poly: Nemochonk %s: 2-bit shortlist LM head ready (%d rows, %.1f MiB, %s rescore)\n",
                         nemochonk_metal::mpp_ready() ? "Metal 4" : "Metal",
                         nr_head, double(sb) / 1048576.0, is_k8 ? "TileQ8_0_K8" : "Q8_0");
        }
    }

    // Upload indirect expert slot tables & in-place repack MXFP4 up (tile16) + down (tile256/tile32)
    int n_tiled_layers = 0;
    int n_t256_layers = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        if (!layers_[il].moe_cache) continue;
        metal_sync_layer_slots((int) il);
        if (il < ms_->down_tiled.size() && ms_->down_tiled[il]) ++n_tiled_layers;
        if (il < ms_->down_tile256.size() && ms_->down_tile256[il]) ++n_t256_layers;
    }
    if (n_tiled_layers > 0) {
        const bool has_mpp = nemochonk_metal::mpp_ready();
        std::fprintf(stderr, "strata-poly: Nemochonk %s: exact zero-skipping MXFP4 %s + tile16-up active on %d MoE layers (mpp=%s)\n",
                     has_mpp ? "Metal 4" : "Metal",
                     (n_t256_layers == n_tiled_layers) ? "tile256" : "tile32",
                     n_tiled_layers, has_mpp ? "yes" : "no");
    }

    // Warm token_embd pages into unified memory when running all-cached on big-RAM Apple Silicon (prevents NAS page faults!)
    if (all_cached() && tok_embd_ && tok_row_ > 0 && n_vocab_ > 0) {
        const size_t emb_bytes = (size_t) n_vocab_ * tok_row_;
        if (emb_bytes <= (size_t(2) << 30) && metal_system_ram_bytes() >= (uint64_t(64) << 30)) {
            const volatile uint8_t* p = tok_embd_;
            volatile uint8_t sink = 0;
            for (size_t off = 0; off < emb_bytes; off += 16384) sink = uint8_t(sink + p[off]);
            if (emb_bytes) sink = uint8_t(sink + p[emb_bytes - 1]);
            (void) sink;
        }
    }
}

void Nemochonk::metal_alloc_caches() {
    if (!ms_) ms_ = new MetalState();
    size_t off = 0;
    for (size_t il = 0; il < blocks_.size(); ++il) {
        Block& B = blocks_[il];
        if (!runs((int) il) || mixer_of_[il] != Mixer::kGdp) continue;
        const size_t conv_floats = (size_t) 3 * (size_t) gdp_channels_;
        const size_t state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
        B.state_off = off;
        B.state_len = conv_floats + state_floats;
        B.conv_state = state_ + off;
        off += conv_floats;
        B.gdp_state = state_ + off;
        off += state_floats;
    }
    if (off != recurrent_floats()) throw std::logic_error("nemochonk: state offsets disagree with recurrent_floats()");

    if (has_attn_) {
        const size_t kv_dim = (size_t) n_kv_attn_ * (size_t) head_dim_;
        const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
        for (size_t il = 0; il < blocks_.size(); ++il) {
            if (!runs((int) il) || mixer_of_[il] != Mixer::kAttn) continue;
            Block& B = blocks_[il];
            if (kv_q8_) {
                B.k_codes = (int8_t*) kv_alloc(kv_dim, 1);
                B.k_scales = (uint16_t*) kv_alloc(kv_dim / 32 * sizeof(uint16_t), 1);
                B.v_codes = (int8_t*) kv_alloc(kv_dim, 1);
                B.v_scales = (uint16_t*) kv_alloc(kv_dim / 32 * sizeof(uint16_t), 1);
            } else {
                B.k_cache = (uint16_t*) kv_alloc(kv_dim * sizeof(uint16_t), 1);
                B.v_cache = (uint16_t*) kv_alloc(kv_dim * sizeof(uint16_t), 1);
            }
            B.idx_keys = (uint16_t*) kv_alloc(idx_row, 1);
        }
    }

    if (!ms_->head_done && n_gdp_ > 0) {
        // 128-byte Apple L2 cacheline-padded (stride 32 uint32s/head) -> zero atomic false sharing across heads!
        const size_t hd_bytes = (size_t) std::max(1, gdp_heads_) * 32u * sizeof(uint32_t);
        ms_->head_done = (uint32_t*) dmalloc(hd_bytes, "nemo head_done");
        zero_vram(ms_->head_done, hd_bytes);
    }
    if (!ms_->moe_grp && n_moe_ > 0) {
        ms_->moe_grp = (nemochonk_metal::NemoMoeGroup*) dmalloc(sizeof(nemochonk_metal::NemoMoeGroup), "nemo moe_grp");
        const uint64_t ram_b = metal_system_ram_bytes();
        const int target_rows = (ram_b >= (uint64_t(128) << 30)) ? std::max({4096, opt_.window})
                              : (ram_b >= (uint64_t(64) << 30))  ? std::max({1600, opt_.window})
                                                                 : std::max({256, opt_.window});
        const int max_r = std::max(64, std::min(nemochonk_metal::kNemoMaxRoutes, target_rows * std::max(1, n_used_)));
        ms_->max_routes = max_r;
        ms_->max_q8_routes = std::min(max_r, 256);
        ms_->mid_f32_floats = (size_t) max_r * (size_t) n_ff_expert_;
        ms_->route_ids = (int32_t*) dmalloc((size_t) max_r * sizeof(int32_t), "nemo route_ids");
        ms_->route_w = (float*) dmalloc((size_t) max_r * sizeof(float), "nemo route_w");
        ms_->mid_f32 = (float*) dmalloc(ms_->mid_f32_floats * sizeof(float), "nemo mid_f32");
        ms_->nz_mask = (uint32_t*) dmalloc((size_t) max_r * (size_t) (n_ff_expert_ / 32) * sizeof(uint32_t), "nemo nz_mask");
        ms_->exp_out = (float*) dmalloc((size_t) max_r * (size_t) latent_ * sizeof(float), "nemo exp_out");
        const int max_cpu_rows = std::max({rows_, opt_.prompt_batch, 64});
        ms_->cpu_lat = (float*) dmalloc((size_t) max_cpu_rows * (size_t) latent_ * sizeof(float), "nemo cpu_lat");
        ms_->dec_hid_q8 = dmalloc((size_t) ms_->max_q8_routes * kernels::native_q8_1_bytes(n_ff_expert_), "nemo dec_hid_q8");
    }
    if (draft_ && !ms_->d_mtp_tok) {
        ms_->d_mtp_tok = (int32_t*) dmalloc(16 * sizeof(int32_t), "nemo mtp chain tok");
        ms_->d_mtp_block = (Likeliest*) dmalloc(8 * sizeof(Likeliest), "nemo mtp chain block");
        ms_->d_mtp_at = (long long*) dmalloc(16 * sizeof(long long), "nemo mtp chain at");
    }
    caches_ready_ = true;
}

void Nemochonk::metal_assign_scratch() {
    if (!ms_) ms_ = new MetalState();
    const size_t n = (size_t) buf_rows_;
    const size_t e = (size_t) n_embd_;
    auto fb = [&](size_t count) { return fbuf(count); };

    shortcut_ = fb(n * e);
    if (n_gdp_ > 0) {
        const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
        gdp_q_ = fb(n * h * d);
        gdp_k_ = fb(n * r * h * d);
        gdp_v_ = fb(n * r * h * v);
        gdp_gate_ = fb(n * h * v);
        gdp_alpha_ = fb(n * h);
        gdp_beta_ = fb(n * r * h);
        gdp_o_ = fb(n * h * v);
        gdp_out_ = fb(n * h * v);
    }
    if (has_attn_) {
        const size_t hd = (size_t) n_head_attn_ * (size_t) head_dim_;
        const size_t kvd = (size_t) n_kv_attn_ * (size_t) head_dim_;
        q_ = fb(n * hd);
        k_ = fb(n * kvd);
        v_ = fb(n * kvd);
        att_ = fb(n * hd);
        ms_->att_part = fb((size_t) ms_->max_split_rows * (size_t) n_head_attn_ * 32u * ((size_t) head_dim_ + 2u));
        idx_k_ = fb(n * (size_t) idx_dim_);
        idx_q_ = fb(n * (size_t) idx_heads_ * (size_t) idx_dim_);
        idx_w_ = fb(n * (size_t) idx_heads_);
        sel_ = (int32_t*) fb(n * (size_t) idx_top_k_);
        score_rows_ = (int) std::max<size_t>(1, std::min<size_t>(n, 64));
        score_ = fb((size_t) score_rows_ * (size_t) opt_.max_context);
    }
    if (n_moe_ > 0) {
        latent_in_ = fb(n * (size_t) latent_);
        latent_out_ = fb(n * (size_t) latent_);
    }

    const int widest_ff = std::max({n_ff_, n_ff_expert_, n_ff_shexp_, n_head_attn_ * head_dim_,
                                    gdp_heads_ * gdp_v_dim_, n_embd_});
    const size_t a10_r = (size_t) ms_->max_a10_rows;
    const size_t sm_r = (size_t) ms_->max_small_rows;
    ms_->xh_main  = (void*) fb((a10_r * e * sizeof(uint16_t) + 3) / 4);
    ms_->xh_short = (void*) fb((a10_r * e * sizeof(uint16_t) + 3) / 4);
    ms_->xh_lat   = (void*) fb((a10_r * (size_t) std::max(32, latent_) * sizeof(uint16_t) + 3) / 4);
    ms_->xh_hid   = (void*) fb((a10_r * (size_t) widest_ff * sizeof(uint16_t) + 3) / 4);
    ms_->xq_short = (void*) fb((sm_r * kernels::native_q8_1_bytes(n_embd_) + 3) / 4);
    ms_->xq_lat   = (void*) fb((sm_r * kernels::native_q8_1_bytes(std::max(32, latent_)) + 3) / 4);
    ms_->xq_hid   = (void*) fb((sm_r * kernels::native_q8_1_bytes(widest_ff) + 3) / 4);
}

void Nemochonk::metal_save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    if (!has_attn_ || n == 0) return;
    sync_st("save rows");
    const size_t kv_dim = (size_t) n_kv_attn_ * (size_t) head_dim_;
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t idx_bytes = (size_t) n * idx_row;
    const size_t kv_row = kv_q8_ ? kv_dim + kv_dim / 32 * sizeof(uint16_t) : kv_dim * sizeof(uint16_t);
    const size_t kv_bytes = (size_t) n * kv_row;
    const size_t codes_bytes = (size_t) n * kv_dim, scales_bytes = (size_t) n * (kv_dim / 32) * sizeof(uint16_t);
    const auto save = [&](const void* src, size_t bytes) {
        ck(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "save rows");
        dst += bytes;
    };
    for (const Block& B : blocks_) {
        if (kv_q8_) {
            if (!B.k_codes) continue;
            save(B.k_codes + (size_t) first * kv_dim, codes_bytes);
            save((const uint8_t*) B.k_scales + (size_t) first * (kv_dim / 32) * sizeof(uint16_t), scales_bytes);
            save(B.v_codes + (size_t) first * kv_dim, codes_bytes);
            save((const uint8_t*) B.v_scales + (size_t) first * (kv_dim / 32) * sizeof(uint16_t), scales_bytes);
        } else {
            if (!B.k_cache) continue;
            save((const uint8_t*) B.k_cache + (size_t) first * kv_row, kv_bytes);
            save((const uint8_t*) B.v_cache + (size_t) first * kv_row, kv_bytes);
        }
        save((const uint8_t*) B.idx_keys + (size_t) first * idx_row, idx_bytes);
    }
}

void Nemochonk::metal_load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    if (!has_attn_ || n == 0) return;
    sync_st("load rows");
    const size_t kv_dim = (size_t) n_kv_attn_ * (size_t) head_dim_;
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t idx_all = (size_t) count * idx_row;
    const size_t idx_skip = (size_t) (first - from) * idx_row;
    const size_t idx_bytes = (size_t) n * idx_row;
    const size_t kv_row = kv_q8_ ? kv_dim + kv_dim / 32 * sizeof(uint16_t) : kv_dim * sizeof(uint16_t);
    const size_t kv_all = (size_t) count * kv_row;
    const size_t kv_skip = (size_t) (first - from) * kv_row;
    const size_t kv_bytes = (size_t) n * kv_row;
    const size_t codes_all = (size_t) count * kv_dim, codes_skip = (size_t) (first - from) * kv_dim;
    const size_t codes_bytes = (size_t) n * kv_dim;
    const size_t scales_all = (size_t) count * (kv_dim / 32) * sizeof(uint16_t);
    const size_t scales_skip = (size_t) (first - from) * (kv_dim / 32) * sizeof(uint16_t);
    const size_t scales_bytes = (size_t) n * (kv_dim / 32) * sizeof(uint16_t);
    const auto load = [&](void* dst, const uint8_t* at, size_t bytes) {
        ck(cudaMemcpy(dst, at, bytes, cudaMemcpyHostToDevice), "load rows");
    };
    for (Block& B : blocks_) {
        if (kv_q8_) {
            if (!B.k_codes) continue;
            load(B.k_codes + (size_t) first * kv_dim, src + codes_skip, codes_bytes);
            src += codes_all;
            load((uint8_t*) B.k_scales + (size_t) first * (kv_dim / 32) * sizeof(uint16_t), src + scales_skip,
                 scales_bytes);
            src += scales_all;
            load(B.v_codes + (size_t) first * kv_dim, src + codes_skip, codes_bytes);
            src += codes_all;
            load((uint8_t*) B.v_scales + (size_t) first * (kv_dim / 32) * sizeof(uint16_t), src + scales_skip,
                 scales_bytes);
            src += scales_all;
        } else {
            if (!B.k_cache) continue;
            load((uint8_t*) B.k_cache + (size_t) first * kv_row, src + kv_skip, kv_bytes);
            src += kv_all;
            load((uint8_t*) B.v_cache + (size_t) first * kv_row, src + kv_skip, kv_bytes);
            src += kv_all;
        }
        load((uint8_t*) B.idx_keys + (size_t) first * idx_row, src + idx_skip, idx_bytes);
        src += idx_all;
    }
}

void Nemochonk::metal_save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.state_len == 0 || !state_) return;
    ck(cudaMemcpyAsync(dst + B.state_off * sizeof(float), state_ + B.state_off, B.state_len * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save state");
}

void Nemochonk::metal_on_zero_draft_gap(int64_t from, int64_t to) {
    if (!draft_ || (int) blocks_.size() <= n_layer_) return;
    Block& B = blocks_[(size_t) n_layer_];
    if (!B.k_cache && !B.k_codes) return;
    from = std::max<int64_t>(0, from);
    to = std::min<int64_t>(to, opt_.max_context);
    if (to <= from) return;
    const size_t rows = (size_t) (to - from);
    const size_t kv_dim = (size_t) n_kv_attn_ * (size_t) head_dim_;
    const size_t idx_bytes = (size_t) idx_dim_ * sizeof(uint16_t);
    if (kv_q8_) {
        const size_t codes_bytes = rows * kv_dim, scales_bytes = rows * (kv_dim / 32) * sizeof(uint16_t);
        zero_vram(B.k_codes + (size_t) from * kv_dim, codes_bytes);
        zero_vram((uint8_t*) B.k_scales + (size_t) from * (kv_dim / 32) * sizeof(uint16_t), scales_bytes);
        zero_vram(B.v_codes + (size_t) from * kv_dim, codes_bytes);
        zero_vram((uint8_t*) B.v_scales + (size_t) from * (kv_dim / 32) * sizeof(uint16_t), scales_bytes);
    } else {
        const size_t kv_bytes = kv_dim * sizeof(uint16_t);
        zero_vram((uint8_t*) B.k_cache + (size_t) from * kv_bytes, rows * kv_bytes);
        zero_vram((uint8_t*) B.v_cache + (size_t) from * kv_bytes, rows * kv_bytes);
    }
    zero_vram((uint8_t*) B.idx_keys + (size_t) from * idx_bytes, rows * idx_bytes);
}

bool Nemochonk::metal_can_record(int n) const {
    const int cap = metal_ro_verify_active(n) ? std::min(ms_->gdp_ro_max_rows, 64) : 16;
    return !basinkv_on() && all_cached() && n >= 1 && n <= cap && ms_ && (n * std::max(1, n_used_) <= ms_->max_routes);
}

int Nemochonk::metal_head_key(int il, int n) const {
    if (il < 0 || (size_t) il >= blocks_.size()) return 0;
    if (blocks_[(size_t) il].mixer != Mixer::kAttn) return 0;
    if (pos_ + n <= 32 && 32 <= idx_top_k_) return 1;
    if (pos_ + n <= 512 && 512 <= idx_top_k_) return 2;
    if (pos_ + n <= idx_top_k_) return 3;
    if (pos_ >= idx_top_k_) return 4 + (int) ((pos_ + n + 2047) / 2048);
    return 100000 + (int) (idx_top_k_ - pos_);
}

bool Nemochonk::metal_ro_verify_supported() const {
    return ro_verify_env_on() && n_gdp_ > 0 && opt_.window > 1 && opt_.window <= 16 &&
           !split_ && !next_ && !pass_ && !basinkv_on() && opt_.batch == 0;
}

bool Nemochonk::metal_ro_verify_active(int t) const {
    return ms_ && ms_->gdp_ro_buf && ms_->gdp_ro_count > 0 &&
           t >= 2 && t <= ms_->gdp_ro_max_rows && !rows_of_ && !in_read_ && !ms_->in_keep_replay;
}

void Nemochonk::metal_on_keep_replay(bool active) {
    if (ms_) ms_->in_keep_replay = active;
}

void Nemochonk::metal_alloc_ro_verify() {
    if (!ms_ || !metal_ro_verify_supported() || ms_->gdp_ro_buf != nullptr) return;
    if (!state_) return;

    const bool big_ram = metal_system_ram_bytes() >= (uint64_t(64) << 30);
    const int max_r = big_ram ? std::max(std::min(rows_, 64), opt_.window) : std::max(std::min(opt_.window, 16), 8);
    const size_t q_ch = (size_t) gdp_heads_ * (size_t) gdp_dim_;
    const size_t k_ch = (size_t) gdp_r_ * q_ch;
    const size_t v_ch = (size_t) gdp_r_ * (size_t) gdp_heads_ * (size_t) gdp_v_dim_;
    const size_t raw_row = q_ch + 2u * k_ch + 2u * v_ch + 4u * (size_t) gdp_heads_;
    const size_t row_stride = (raw_row + 63u) & ~size_t(63u);

    ms_->gdp_layer_to_ro_idx.assign(blocks_.size(), -1);
    std::vector<int> gdp_layers;
    for (size_t il = 0; il < blocks_.size(); ++il) {
        if (!runs((int) il) || blocks_[il].mixer != Mixer::kGdp) continue;
        ms_->gdp_layer_to_ro_idx[il] = (int) gdp_layers.size();
        gdp_layers.push_back((int) il);
    }
    if (gdp_layers.empty()) return;

    const size_t layer_floats = (size_t) max_r * row_stride;
    const size_t total_bytes = gdp_layers.size() * layer_floats * sizeof(float);
    ms_->gdp_ro_buf = (float*) dmalloc(total_bytes, "nemo gdp ro_verify");
    ms_->gdp_ro_layers = (nemochonk_metal::NemoGdpCommitLayer*) dmalloc(
        gdp_layers.size() * sizeof(nemochonk_metal::NemoGdpCommitLayer), "nemo gdp ro_layers");

    std::vector<nemochonk_metal::NemoGdpCommitLayer> h_layers(gdp_layers.size());
    for (size_t k = 0; k < gdp_layers.size(); ++k) {
        const Block& B = blocks_[(size_t) gdp_layers[k]];
        h_layers[k].conv_state = B.conv_state;
        h_layers[k].gdp_state = B.gdp_state;
        h_layers[k].ro_buf = ms_->gdp_ro_buf + k * layer_floats;
    }
    h2d(ms_->gdp_ro_layers, h_layers.data(), h_layers.size() * sizeof(nemochonk_metal::NemoGdpCommitLayer));
    ms_->gdp_ro_count = (int) gdp_layers.size();
    ms_->gdp_ro_max_rows = max_r;
    ms_->gdp_ro_row_stride = row_stride;
}

void Nemochonk::metal_commit_ro_verify(int n) {
    if (n <= 0 || !ms_ || !ms_->gdp_ro_buf || !ms_->gdp_ro_layers || ms_->gdp_ro_count <= 0) return;
    nemochonk_metal::gdp_commit_all(
        ms_->gdp_ro_layers, state_, ms_->gdp_ro_buf, ms_->gdp_ro_row_stride,
        ms_->gdp_ro_count, n, gdp_heads_, gdp_dim_, gdp_v_dim_, gdp_r_, st_);
}

bool Nemochonk::metal_group_needs_q8(const void* mats_ptr, int count, int ni, int n) const noexcept {
    if (!ms_ || n <= 0 || n > ms_->max_small_rows) return false;
    const auto* mats = static_cast<const MatOut*>(mats_ptr);
    const bool a10_ok = (n <= ms_->max_a10_rows) && (n <= metal_a10_max_decode_rows()) &&
                        (metal_dense_a10_enabled() || metal_dense_simt_k8_standalone_enabled());
    const bool pack_on = metal_planar_pack_registry_active();
    bool handled[8] = {};
    if (a10_ok) {
        for (int i = 0; i < count; ++i) {
            if (handled[i] || !mats[i].w || !mats[i].w->p || mats[i].w->scale != 1.0f || mats[i].w->n_in != ni) continue;
            if (float_mat(mats[i].w->type)) { handled[i] = true; continue; }
            const int ty = (int) mats[i].w->type;
            const PlanarPackFormat fmt0 = pack_on ? metal_planar_pack_query(mats[i].w->p) : PlanarPackFormat::None;
            const void* ws[8];
            int n_outs[8];
            int idx[8];
            int k = 0;
            for (int j = i; j < count && k < 8; ++j) {
                if (handled[j] || !mats[j].w || !mats[j].w->p) continue;
                if ((int) mats[j].w->type == ty && mats[j].w->scale == 1.0f && mats[j].w->n_in == ni) {
                    const PlanarPackFormat fmtj = pack_on ? metal_planar_pack_query(mats[j].w->p) : PlanarPackFormat::None;
                    if (fmtj != fmt0) continue;
                    ws[k] = mats[j].w->p;
                    n_outs[k] = mats[j].w->n_out;
                    idx[k] = j;
                    ++k;
                }
            }
            if (k >= 1 && (metal_dense_a10_many_fits(ty, ni, n_outs, k, n) ||
                           metal_dense_simt_k8_many_fits(ty, ws, ni, n_outs, k, n))) {
                for (int m = 0; m < k; ++m) handled[idx[m]] = true;
            }
        }
    }
    for (int i = 0; i < count; ++i) {
        if (!handled[i] && mats[i].w && mats[i].w->p && !float_mat(mats[i].w->type)) return true;
    }
    return false;
}

// Fast multi-matrix dense projection helper on Metal:
// Fuses matching quantized matrices into 1 Apple10 NAX dense_a10 / pure-SIMT TileQ8_0_K8 dispatch
// (or native_mmvq_many_rows), falling back cleanly to Engine::lin() for prefill / F32 / BF16.
void Nemochonk::metal_lin_group(const void* mats_ptr, int count, int ni,
                                const float* x, const void* x_h, const void* xq, int n) {
    const auto* mats = static_cast<const MatOut*>(mats_ptr);
    bool done[8] = {};

    // 1) Try Apple10 NAX dense_a10 / pure-SIMT TileQ8_0_K8 multi-matrix single dispatch (n = 1..32, shared FP16 x_h)
    if (x_h && n >= 1 && n <= metal_a10_max_decode_rows() &&
        (metal_dense_a10_enabled() || metal_dense_simt_k8_standalone_enabled())) {
        const bool pack_on = metal_planar_pack_registry_active();
        for (int i = 0; i < count; ++i) {
            if (done[i] || !mats[i].w || !mats[i].w->p || mats[i].w->scale != 1.0f || mats[i].w->n_in != ni) continue;
            const int ty = (int) mats[i].w->type;
            if (float_mat(mats[i].w->type)) continue;
            const PlanarPackFormat fmt0 = pack_on ? metal_planar_pack_query(mats[i].w->p) : PlanarPackFormat::None;
            const void* ws[8];
            float* ys[8];
            int n_outs[8];
            int idx[8];
            int k = 0;
            for (int j = i; j < count && k < 8; ++j) {
                if (done[j] || !mats[j].w || !mats[j].w->p) continue;
                if ((int) mats[j].w->type == ty && mats[j].w->scale == 1.0f && mats[j].w->n_in == ni) {
                    const PlanarPackFormat fmtj = pack_on ? metal_planar_pack_query(mats[j].w->p) : PlanarPackFormat::None;
                    if (fmtj != fmt0) continue;
                    ws[k] = mats[j].w->p;
                    ys[k] = mats[j].y;
                    n_outs[k] = mats[j].w->n_out;
                    idx[k] = j;
                    ++k;
                }
            }
            const bool fits = (k >= 1) &&
                (metal_dense_a10_many_fits(ty, ni, n_outs, k, n) ||
                 metal_dense_simt_k8_many_fits(ty, ws, ni, n_outs, k, n));
            if (fits && metal_dense_a10_mul_many_f16(ty, ws, x_h, ys, n_outs, k, ni, n, st_)) {
                for (int m = 0; m < k; ++m) done[idx[m]] = true;
            }
        }
    }

    // 2) Try native_mmvq_many_rows for remaining quantized matrices (n in 1..16, shared Q8_1 xq)
    if (xq && n >= 1 && n <= 16) {
        for (int i = 0; i < count; ++i) {
            if (done[i] || !mats[i].w || !mats[i].w->p || mats[i].w->scale != 1.0f || mats[i].w->n_in != ni) continue;
            if (float_mat(mats[i].w->type)) continue;
            const int ty = (int) mats[i].w->type;
            kernels::NativeMmvqMany many{};
            int idx[8];
            int k = 0;
            for (int j = i; j < count && k < 8; ++j) {
                if (done[j] || !mats[j].w || !mats[j].w->p) continue;
                if ((int) mats[j].w->type == ty && mats[j].w->scale == 1.0f && mats[j].w->n_in == ni) {
                    many.w[k] = mats[j].w->p;
                    many.x_q8_1[k] = xq;
                    many.y[k] = mats[j].y;
                    many.n_out[k] = mats[j].w->n_out;
                    idx[k] = j;
                    ++k;
                }
            }
            many.count = k;
            if (k >= 2 && kernels::native_mmvq_many_rows_fits(ty, many, ni, n)) {
                kernels::native_mmvq_many_rows(ty, many, ni, n, st_);
                for (int m = 0; m < k; ++m) done[idx[m]] = true;
            }
        }
    }

    // 3) Fallback to Engine::lin() with SameX caching for any remaining matrices (prefill, F32, BF16, singletons)
    bool any_left = false;
    for (int i = 0; i < count; ++i) if (!done[i]) { any_left = true; break; }
    if (!any_left) return;
    SameX same(*this);
    bool any_big_k8 = false;
    for (int i = 0; i < count; ++i) {
        if (done[i] || !mats[i].w || !mats[i].w->p) continue;
        const Dev& w = *mats[i].w;
        if (w.type == 8u && metal_planar_pack_registry_active() &&
            metal_planar_pack_query(w.p) == PlanarPackFormat::Q8_0_K8 &&
            uint64_t(w.n_in) * uint64_t(w.n_out) * 2ULL > (64ULL << 20)) {
            any_big_k8 = true;
            break;
        }
    }
    const void* pref_xh = (!any_big_k8 && n >= kStageRows) ? prepare_half_x(x, ni, n, true) : nullptr;
    for (int i = 0; i < count; ++i) {
        if (done[i] || !mats[i].w || !mats[i].w->p) continue;
        const Dev& w = *mats[i].w;
        const bool big_k8 = (w.type == 8u && metal_planar_pack_registry_active() &&
                             metal_planar_pack_query(w.p) == PlanarPackFormat::Q8_0_K8 &&
                             uint64_t(w.n_in) * uint64_t(w.n_out) * 2ULL > (64ULL << 20));
        if (big_k8) {
            // Chunk large TileQ8_0_K8 matrices (e.g. 3072x12288 dense FFN, 36 MiB INT8) into <=24 MiB X slices
            // for INT8 GEMM (rem >= 128) and <=16-row SIMT TileQ8_0_K8 slices for small/tail batches (rem < 128)!
            const int max_i8_rows = std::max(128, (int) (((24ULL << 20) / (size_t) std::max(1, ni)) & ~size_t(127)));
            const int max_simt = std::min(ms_->max_a10_rows, metal_a10_max_decode_rows());
            for (int r0 = 0; r0 < n; ) {
                const int rem = n - r0;
                if (rem >= 128) {
                    const int c = std::min(rem, max_i8_rows);
                    const float* xr = x + (size_t) r0 * (size_t) ni;
                    const void* xh_c = prepare_half_x(xr, ni, c, true);
                    if (xh_c) {
                        lin_half(w, xr, mats[i].y + (size_t) r0 * (size_t) w.n_out, c, xh_c);
                        r0 += c;
                        continue;
                    }
                }
                const void* ws1[1] = {w.p};
                int no1[1] = {w.n_out};
                int c = std::min(rem, max_simt);
                while (c > 1 &&
                       !metal_dense_a10_many_fits(8, ni, no1, 1, c) &&
                       !metal_dense_simt_k8_many_fits(8, ws1, ni, no1, 1, c)) {
                    c = (c > 8) ? 8 : (c > 4) ? 4 : (c > 2) ? 2 : 1;
                }
                const float* xr = x + (size_t) r0 * (size_t) ni;
                to_half(xr, ms_->xh_hid, ni, ni, c, st_);
                float* ys1[1] = {mats[i].y + (size_t) r0 * (size_t) w.n_out};
                if (!metal_dense_a10_mul_many_f16(8, ws1, ms_->xh_hid, ys1, no1, 1, ni, c, st_)) {
                    if (xq != nullptr) {
                        planar_q8_k8_mmvq(
                            w.p,
                            static_cast<const uint8_t*>(xq) + size_t(r0) * kernels::native_q8_1_bytes(ni),
                            ys1[0], ni, w.n_out, c, st_);
                    } else {
                        throw std::runtime_error("nemochonk metal: big TileQ8_0_K8 chunk dispatch failed");
                    }
                }
                r0 += c;
            }
            continue;
        }
        if (pref_xh && !float_mat(w.type)) {
            lin_half(w, x, mats[i].y, n, pref_xh);
        } else {
            lin(w, x, mats[i].y, n, float_mat(w.type) ? nullptr : xq);
        }
    }
}

void Nemochonk::metal_gdp_layer(Block& B, int il, int n) {
    const bool use_a10 = (n <= ms_->max_a10_rows);
    const bool skip_proj = std::exchange(ms_->mixer_proj_done, false);
    if (!skip_proj) {
        const MatOut proj[6] = {
            {&B.wq, gdp_q_}, {&B.wk, gdp_k_}, {&B.wv, gdp_v_},
            {&B.wg, gdp_gate_}, {&B.alpha, gdp_alpha_}, {&B.beta, gdp_beta_},
        };
        const bool need_q8_in = metal_group_needs_q8(proj, 6, n_embd_, n);
        metal_lin_group(proj, 6, n_embd_, xn_, use_a10 ? ms_->xh_main : nullptr, need_q8_in ? xq_ : nullptr, n);
    }

    const MatOut wo_m[1] = {{&B.wo, ao_}};
    const bool need_q8_out = metal_group_needs_q8(wo_m, 1, gdp_heads_ * gdp_v_dim_, n);
    float* const snap_conv = (!ro_verify_ && snap_bits_) ? snap_at_ + (B.conv_state - state_) : nullptr;
    float* const snap_state = (!ro_verify_ && snap_bits_) ? snap_at_ + (B.gdp_state - state_) : nullptr;
    void* out_h = use_a10 ? ms_->xh_hid : nullptr;
    void* out_q8 = need_q8_out ? ms_->xq_hid : nullptr;

    float* ro_buf = nullptr;
    size_t ro_stride = 0;
    if (ro_verify_ && ms_->gdp_ro_buf && il >= 0 && (size_t) il < ms_->gdp_layer_to_ro_idx.size()) {
        const int ridx = ms_->gdp_layer_to_ro_idx[(size_t) il];
        if (ridx >= 0) {
            ro_buf = ms_->gdp_ro_buf + (size_t) ridx * (size_t) ms_->gdp_ro_max_rows * ms_->gdp_ro_row_stride;
            ro_stride = ms_->gdp_ro_row_stride;
        }
    }

    const bool use_prefill_gdp =
        (n >= 32) && !ro_verify_ && snap_bits_ == 0u && !need_q8_out &&
        gdp_dim_ == 128 && gdp_v_dim_ == 64 && gdp_r_ == 3 &&
        ms_->mid_f32 != nullptr &&
        nemochonk_metal::gdp_prefill_buf_floats(n, gdp_heads_, 128, 64, 3) <= ms_->mid_f32_floats;

    if (use_prefill_gdp) {
        nemochonk_metal::gdp_prefill_d128_v64(
            gdp_q_, gdp_k_, gdp_v_, gdp_gate_, gdp_alpha_, gdp_beta_,
            fp(B.conv1d), fp(B.ssm_dt), fp(B.ssm_a), fp(B.ssm_norm),
            B.conv_state, B.gdp_state, gdp_o_, ms_->mid_f32,
            gdp_out_, out_h, nullptr,
            n, gdp_heads_, rms_eps_, st_);
    } else {
        nemochonk_metal::gdp_fused(
            gdp_q_, gdp_k_, gdp_v_, gdp_gate_, gdp_alpha_, gdp_beta_,
            fp(B.conv1d), fp(B.ssm_dt), fp(B.ssm_a), fp(B.ssm_norm),
            B.conv_state, B.gdp_state, gdp_o_,
            gdp_out_, out_h, out_q8,
            snap_conv, snap_state, ms_->head_done, snap_stride_,
            ro_buf, ro_stride,
            n, gdp_heads_, gdp_dim_, gdp_v_dim_, gdp_r_, rms_eps_, ro_verify_ ? 0u : snap_bits_, st_);
    }

    metal_lin_group(wo_m, 1, gdp_heads_ * gdp_v_dim_, gdp_out_, out_h, out_q8, n);
}

void Nemochonk::metal_attn_layer(Block& B, int il, int n, int64_t pos) {
    const bool use_at = (il < n_layer_ || (ms_ && ms_->mtp_chain_rec)) && (recording_ || whole_rec_);
    const long long* at_ptr = use_at ? at_ : nullptr;
    const bool use_a10 = (n <= ms_->max_a10_rows);
    const int kv_dim = n_kv_attn_ * head_dim_;

    // Determine whether indexer scoring/selection is needed for this call (head_key isolates dense vs sparse during capture!)
    const int dense = (int) std::clamp<int64_t>((int64_t) idx_top_k_ - pos, 0, n);
    const bool need_idx = (dense < n);
    const bool skip_proj = std::exchange(ms_->mixer_proj_done, false);

    if (!skip_proj) {
        if (need_idx) {
            const MatOut proj[5] = {
                {&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_}, {&B.idx_proj, idx_w_},
            };
            const bool need_q8 = metal_group_needs_q8(proj, 5, n_embd_, n);
            metal_lin_group(proj, 5, n_embd_, xn_, use_a10 ? ms_->xh_main : nullptr, need_q8 ? xq_ : nullptr, n);
        } else {
            const MatOut proj[4] = {
                {&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_},
            };
            const bool need_q8 = metal_group_needs_q8(proj, 4, n_embd_, n);
            metal_lin_group(proj, 4, n_embd_, xn_, use_a10 ? ms_->xh_main : nullptr, need_q8 ? xq_ : nullptr, n);
        }
    }

    const MatOut iq_m[1] = {{&B.idx_q_b, idx_q_}};
    const bool need_iq_q8 = need_idx && metal_group_needs_q8(iq_m, 1, n_embd_, n);
    void* idx_q_h = (need_idx && use_a10) ? ms_->xh_hid : nullptr;
    void* idx_q_q8 = need_iq_q8 ? ms_->xq_hid : nullptr;
    nemochonk_metal::attn_prep_at(
        k_, v_, h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b),
        kv_q8_ ? (void*) B.k_codes : (void*) B.k_cache, kv_q8_ ? (void*) B.k_scales : nullptr,
        kv_q8_ ? (void*) B.v_codes : (void*) B.v_cache, kv_q8_ ? (void*) B.v_scales : nullptr,
        B.idx_keys,
        need_idx ? xn_ : nullptr, need_idx ? fp(B.idx_q_norm) : nullptr, need_idx ? fp(B.idx_q_norm_b) : nullptr,
        need_idx ? fo_ : nullptr, idx_q_h, idx_q_q8,
        at_ptr, pos, kv_dim, idx_dim_, n_embd_, n, kv_q8_, need_idx, idx_norm_eps_, st_);

    if (need_idx) {
        metal_lin_group(iq_m, 1, n_embd_, fo_, idx_q_h, idx_q_q8, n);

        const float wscale = 1.0f / std::sqrt((float) (idx_dim_ * idx_heads_));
        const int room_keys = use_at
            ? (int) std::min<int64_t>(opt_.max_context, ((pos + n + 2047) / 2048) * 2048)
            : (int) (pos + n);
        for (int t0 = dense; t0 < n; t0 += score_rows_) {
            const int c = std::min(score_rows_, n - t0);
            nemochonk_metal::idx_score_at(
                idx_q_ + (size_t) t0 * (size_t) idx_heads_ * (size_t) idx_dim_,
                idx_w_ + (size_t) t0 * (size_t) idx_heads_,
                B.idx_keys, score_, at_ptr, pos, opt_.max_context, c, t0,
                use_at ? room_keys : (int) (pos + t0 + c), idx_heads_, wscale, st_);
            nemochonk_metal::idx_select_at(
                score_, sel_ + (size_t) t0 * (size_t) idx_top_k_,
                at_ptr, pos, opt_.max_context, idx_top_k_, c, t0, idx_top_k_, st_);
        }
    }

    const float scale = 1.0f / std::sqrt((float) head_dim_);
    void* att_h = use_a10 ? ms_->xh_hid : nullptr;
    nemochonk_metal::attend_mqa_at(
        q_,
        kv_q8_ ? (const void*) B.k_codes : (const void*) B.k_cache, kv_q8_ ? (const void*) B.k_scales : nullptr,
        kv_q8_ ? (const void*) B.v_codes : (const void*) B.v_cache, kv_q8_ ? (const void*) B.v_scales : nullptr,
        need_idx ? sel_ : nullptr, att_, att_h, ms_->att_part,
        at_ptr, pos, n, n_head_attn_, head_dim_, idx_top_k_, idx_top_k_, dense, kv_q8_, scale, st_);

    const MatOut woa_m[1] = {{&B.wo_a, ao_}};
    metal_lin_group(woa_m, 1, n_head_attn_ * head_dim_, att_, att_h, nullptr, n);
}

void Nemochonk::metal_attn_store_only(Block& B, int n, int64_t pos) {
    if (n <= 0) return;
    const int kv_dim = n_kv_attn_ * head_dim_;
    const MatOut proj[3] = {{&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_}};
    const bool use_a10 = (n <= ms_->max_a10_rows);
    void* xh = nullptr;
    if (use_a10 && !metal_group_needs_q8(proj, 3, n_embd_, n)) {
        metal_detail::dense_a10_f32_to_half_raw(xn_, ms_->xh_main, (size_t) n * (size_t) n_embd_, st_);
        xh = ms_->xh_main;
    }
    metal_lin_group(proj, 3, n_embd_, xn_, xh, xh ? nullptr : ((n <= ms_->max_small_rows) ? xq_ : nullptr), n);
    nemochonk_metal::attn_prep_at(
        k_, v_, h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b),
        kv_q8_ ? (void*) B.k_codes : (void*) B.k_cache, kv_q8_ ? (void*) B.k_scales : nullptr,
        kv_q8_ ? (void*) B.v_codes : (void*) B.v_cache, kv_q8_ ? (void*) B.v_scales : nullptr,
        B.idx_keys, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, pos, kv_dim, idx_dim_, n_embd_, n, kv_q8_, false, idx_norm_eps_, st_);
}

void Nemochonk::metal_dense_ffn(const Block& B, int, int n) {
    const bool use_a10 = (n <= ms_->max_a10_rows);
    const MatOut up_m[1] = {{&B.ffn_up, h_}};
    const bool up_q8 = metal_group_needs_q8(up_m, 1, n_embd_, n);
    metal_lin_group(up_m, 1, n_embd_, xn_, use_a10 ? ms_->xh_main : nullptr, up_q8 ? xq_ : nullptr, n);

    const MatOut dn_m[1] = {{&B.ffn_down, fo_}};
    const bool dn_q8 = metal_group_needs_q8(dn_m, 1, n_ff_, n);
    void* mid_h = use_a10 ? ms_->xh_hid : nullptr;
    void* mid_q8 = dn_q8 ? ms_->xq_hid : nullptr;
    nemochonk_metal::sqrelu_clamp(h_, h_, mid_h, mid_q8, n * n_ff_, 16.0f, st_);

    metal_lin_group(dn_m, 1, n_ff_, h_, mid_h, mid_q8, n);
}

void Nemochonk::metal_moe_ffn(const Block& B, int il, int n) {
    Layer& L = layers_[(size_t) il];
    const bool use_a10 = (n <= ms_->max_a10_rows);

    // Ensure per-layer indirect slot table & MXFP4 tile32 state match L.slot (handles resize_cache()!)
    if (!recording_ && !whole_rec_) {
        metal_sync_layer_slots(il);
    }

    const bool fast_mxfp4 = all_cached() && ((size_t) il < ms_->down_tiled.size() && ms_->down_tiled[(size_t) il] &&
                                             L.gu_type == kTypeMXFP4 && L.d_type == kTypeMXFP4);
    const bool up_t16 = fast_mxfp4 && ((size_t) il < ms_->up_tiled.size() && ms_->up_tiled[(size_t) il]);
    const bool dn_t256 = fast_mxfp4 && ((size_t) il < ms_->down_tile256.size() && ms_->down_tile256[(size_t) il]);
    const int route_cap = fast_mxfp4 ? ms_->max_routes : ms_->max_q8_routes;
    const int chunk_rows = std::max(1, std::min(n, route_cap / std::max(1, n_used_)));

    const MatOut sh_u[1] = {{&L.sh_up, h_}};
    const MatOut sh_d[1] = {{&L.sh_down, fo_}};
    const MatOut lup_m[1] = {{&B.latent_up, h_}};
    const bool sh_u_q8 = metal_group_needs_q8(sh_u, 1, n_embd_, n);
    const bool sh_d_q8 = metal_group_needs_q8(sh_d, 1, n_ff_shexp_, n);
    const bool lup_q8 = metal_group_needs_q8(lup_m, 1, latent_, n);

    // Fast concurrent 3-wave ParallelScope path: overlap Shared Expert (L.sh_up/sqrelu/L.sh_down -> fo_)
    // with Routed MXFP4 Experts (route_group / moe_up / moe_down -> exp_out) with ZERO data hazards!
    if (fast_mxfp4 && n <= chunk_rows && opt_.metal_optimize) {
        const void* const* slot_tab = ms_->layer_slots[(size_t) il];
        const int g_cap = std::min(n_expert_, n * n_used_);
        const bool use_mpp = (n >= 256) && mpp_up_env_on();
        void* sh_h = use_a10 ? ms_->xh_hid : nullptr;
        void* sh_q8 = sh_d_q8 ? ms_->xq_hid : nullptr;
        const bool par_ok = (n <= ms_->max_a10_rows);

        // Wave A: L.sh_up (xn_ -> h_) || route_group (rl_ -> route_ids/route_w/moe_grp)
        {
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_ok);
            metal_lin_group(sh_u, 1, n_embd_, xn_, use_a10 ? ms_->xh_main : nullptr, sh_u_q8 ? xq_ : nullptr, n);
            nemochonk_metal::route_group(rl_, fp(B.probs_b_dev), ms_->route_ids, ms_->route_w,
                                         ms_->moe_grp, n, n_expert_, n_used_, w_norm_, kMinWeightSum, w_scale_, st_);
        }
        // Wave B: sqrelu_clamp (h_ -> xh_hid/xq_hid) || moe_up_sqrelu_mxfp4 (latent_in_ -> mid_f32, nz_mask)
        {
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_ok);
            nemochonk_metal::sqrelu_clamp(h_, h_, sh_h, sh_q8, n * n_ff_shexp_, 16.0f, st_);
            nemochonk_metal::moe_up_sqrelu_mxfp4(
                slot_tab, ms_->moe_grp, latent_in_, ms_->mid_f32, ms_->nz_mask,
                0u, latent_, n_ff_expert_, g_cap, 16.0f, use_mpp, st_, up_t16);
        }
        // Wave C: L.sh_down (h_/xh_hid -> fo_) || moe_down_mxfp4_sparse (mid_f32/nz_mask -> exp_out)
        {
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_ok);
            metal_lin_group(sh_d, 1, n_ff_shexp_, h_, sh_h, sh_q8, n);
            nemochonk_metal::moe_down_mxfp4_sparse(
                slot_tab, ms_->moe_grp, ms_->mid_f32, ms_->nz_mask, ms_->exp_out,
                L.gu2(), n_ff_expert_, latent_, g_cap, use_mpp, st_, dn_t256);
        }

        void* lat_h = use_a10 ? ms_->xh_lat : nullptr;
        void* lat_q8 = lup_q8 ? ms_->xq_lat : nullptr;
        nemochonk_metal::moe_combine_norm(ms_->exp_out, ms_->route_w, nullptr, fp(B.routed_norm),
                                          latent_out_, lat_h, lat_q8, latent_, n_used_, n, rms_eps_, st_);
        if (!recording_ && !whole_rec_) stats_.gpu_experts += (int64_t) n * (int64_t) n_used_;

        metal_lin_group(lup_m, 1, latent_, latent_out_, lat_h, lat_q8, n);
        return;
    }

    // 1) Shared expert (reads post-mixer normed xn_) -> fo_
    {
        metal_lin_group(sh_u, 1, n_embd_, xn_, use_a10 ? ms_->xh_main : nullptr, sh_u_q8 ? xq_ : nullptr, n);
        void* sh_h = use_a10 ? ms_->xh_hid : nullptr;
        void* sh_q8 = sh_d_q8 ? ms_->xq_hid : nullptr;
        nemochonk_metal::sqrelu_clamp(h_, h_, sh_h, sh_q8, n * n_ff_shexp_, 16.0f, st_);
        metal_lin_group(sh_d, 1, n_ff_shexp_, h_, sh_h, sh_q8, n);
    }

    // 2) Routed experts: 100% GPU all-cached path (multi-chunk or non-MXFP4)
    if (all_cached()) {
        const void* const* slot_tab = ms_->layer_slots[(size_t) il];

        for (int t0 = 0; t0 < n; t0 += chunk_rows) {
            const int c = std::min(chunk_rows, n - t0);
            const int c_routes = c * n_used_;
            ProfNExpertScope prof_moe_scope(n_expert_, n_used_, c);
            const float* rl_c = rl_ + (size_t) t0 * (size_t) n_expert_;
            const float* lat_c = latent_in_ + (size_t) t0 * (size_t) latent_;
            float* out_c = latent_out_ + (size_t) t0 * (size_t) latent_;

            nemochonk_metal::route_group(rl_c, fp(B.probs_b_dev), ms_->route_ids, ms_->route_w,
                                         fast_mxfp4 ? ms_->moe_grp : nullptr,
                                         c, n_expert_, n_used_, w_norm_, kMinWeightSum, w_scale_, st_);

            if (fast_mxfp4) {
                const int g_cap = std::min(n_expert_, c_routes);
                const bool use_mpp = (c >= 256) && mpp_up_env_on();
                nemochonk_metal::moe_up_sqrelu_mxfp4(
                    slot_tab, ms_->moe_grp, lat_c, ms_->mid_f32, ms_->nz_mask,
                    0u, latent_, n_ff_expert_, g_cap, 16.0f, use_mpp, st_, up_t16);
                nemochonk_metal::moe_down_mxfp4_sparse(
                    slot_tab, ms_->moe_grp, ms_->mid_f32, ms_->nz_mask, ms_->exp_out,
                    L.gu2(), n_ff_expert_, latent_, g_cap, use_mpp, st_, dn_t256);
            } else {
                const size_t q8_lat_b = kernels::native_q8_1_bytes(latent_);
                const size_t q8_hid_b = kernels::native_q8_1_bytes(n_ff_expert_);
                // Quantize chunk latent_in_ -> ms_->xq_lat (note: c <= chunk_rows <= 64 when n_used >= 4)
                void* q_in = (c <= ms_->max_small_rows) ? ms_->xq_lat : q8_;
                kernels::native_quantize_q8_1(lat_c, q_in, latent_ * c, 1, st_);

                kernels::MmvqIds up{};
                up.table = slot_tab;
                up.ids = ms_->route_ids;
                up.offset = 0;
                up.x = q_in;
                up.x_stride = q8_lat_b;
                up.x_every = n_used_;
                up.y = ms_->mid_f32;
                up.y_stride = (size_t) n_ff_expert_;
                if (!kernels::native_mmvq_ids((int) L.gu_type, up, c_routes, latent_, n_ff_expert_, st_)) {
                    throw std::runtime_error("nemochonk metal: native_mmvq_ids up failed for type " +
                                             std::to_string(L.gu_type));
                }

                nemochonk_metal::sqrelu_clamp(ms_->mid_f32, nullptr, nullptr, ms_->dec_hid_q8,
                                              c_routes * n_ff_expert_, 16.0f, st_);

                kernels::MmvqIds dn{};
                dn.table = slot_tab;
                dn.ids = ms_->route_ids;
                dn.offset = L.gu2();
                dn.x = ms_->dec_hid_q8;
                dn.x_stride = q8_hid_b;
                dn.x_every = 1;
                dn.y = ms_->exp_out;
                dn.y_stride = (size_t) latent_;
                if (!kernels::native_mmvq_ids((int) L.d_type, dn, c_routes, n_ff_expert_, latent_, st_)) {
                    throw std::runtime_error("nemochonk metal: native_mmvq_ids down failed for type " +
                                             std::to_string(L.d_type));
                }
            }

            const size_t q8_lat_row_b = kernels::native_q8_1_bytes(latent_);
            void* lat_h = use_a10 ? (void*) ((uint8_t*) ms_->xh_lat + (size_t) t0 * (size_t) latent_ * sizeof(uint16_t)) : nullptr;
            void* lat_q8 = lup_q8
                ? (void*) ((uint8_t*) ms_->xq_lat + (size_t) t0 * q8_lat_row_b) : nullptr;
            nemochonk_metal::moe_combine_norm(ms_->exp_out, ms_->route_w, nullptr, fp(B.routed_norm),
                                              out_c, lat_h, lat_q8, latent_, n_used_, c, rms_eps_, st_);
        }
        if (!recording_ && !whole_rec_) stats_.gpu_experts += (int64_t) n * (int64_t) n_used_;

        metal_lin_group(lup_m, 1, latent_, latent_out_,
                        use_a10 ? ms_->xh_lat : nullptr,
                        lup_q8 ? ms_->xq_lat : nullptr, n);
        return;
    }

    // 3) Hybrid (!all_cached) UMA path: GPU for cached slots, CPU pool for uncached experts!
    sync_st("nemo hybrid moe");
    const auto* rl_host = static_cast<const float*>(gpu::host_view(rl_));
    const auto* lat_host = static_cast<const float*>(gpu::host_view(latent_in_));
    std::vector<float> rl_tmp, lat_tmp;
    if (!rl_host) {
        rl_tmp.resize((size_t) n * (size_t) n_expert_);
        ck(cudaMemcpy(rl_tmp.data(), rl_, rl_tmp.size() * sizeof(float), cudaMemcpyDeviceToHost), "nemo rl d2h");
        rl_host = rl_tmp.data();
    }
    if (!lat_host) {
        lat_tmp.resize((size_t) n * (size_t) latent_);
        ck(cudaMemcpy(lat_tmp.data(), latent_in_, lat_tmp.size() * sizeof(float), cudaMemcpyDeviceToHost), "nemo lat d2h");
        lat_host = lat_tmp.data();
    }

    ms_->hyb_ids.resize((size_t) n * (size_t) n_used_);
    ms_->hyb_w.resize((size_t) n * (size_t) n_used_);
    ms_->hyb_tmp.resize(2 * (size_t) n_expert_);
    for (int t = 0; t < n; ++t) {
        route(il, rl_host + (size_t) t * (size_t) n_expert_, tok_ ? tok_[(size_t) t] : -1,
              ms_->hyb_ids.data() + (size_t) t * (size_t) n_used_,
              ms_->hyb_w.data() + (size_t) t * (size_t) n_used_,
              ms_->hyb_tmp.data());
    }

    ms_->hyb_cpu.clear();
    ms_->hyb_g_tok.clear();
    ms_->hyb_g_k.clear();
    ms_->hyb_g_exp.clear();
    ms_->hyb_g_w.clear();

    // Per-(row, k) weight array passed to combine (0 for CPU slots so only GPU slots contribute to exp_out sum)
    std::vector<float> gpu_only_w((size_t) n * (size_t) n_used_, 0.0f);
    for (int t = 0; t < n; ++t) {
        for (int k = 0; k < n_used_; ++k) {
            const int e = ms_->hyb_ids[(size_t) t * (size_t) n_used_ + (size_t) k];
            const float w = ms_->hyb_w[(size_t) t * (size_t) n_used_ + (size_t) k];
            if (e < 0 || e >= n_expert_ || w == 0.0f) continue;
            const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
            if (ui < use_.size()) ++use_[ui];
            if (L.slot[(size_t) e]) {
                ms_->hyb_g_tok.push_back(t);
                ms_->hyb_g_k.push_back(k);
                ms_->hyb_g_exp.push_back(e);
                ms_->hyb_g_w.push_back(w);
                gpu_only_w[(size_t) t * (size_t) n_used_ + (size_t) k] = w;
                ++stats_.gpu_experts;
            } else {
                CpuExpert c{};
                c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                c.down = L.exp_down + (size_t) e * L.d_bytes;
                c.weight = w;
                c.row = t;
                ms_->hyb_cpu.push_back(c);
                ++stats_.cpu_experts;
            }
        }
    }

    const int n_gpu = (int) ms_->hyb_g_exp.size();
    const bool cpu_any = !ms_->hyb_cpu.empty();

    // Run CPU uncached experts directly into UMA ms_->cpu_lat
    if (cpu_any) {
        auto* cpu_dst = static_cast<float*>(gpu::host_view(ms_->cpu_lat));
        std::vector<float> tmp_cpu;
        if (!cpu_dst) {
            tmp_cpu.resize((size_t) n * (size_t) latent_, 0.0f);
            cpu_dst = tmp_cpu.data();
        }
        strata::poly::cpu_experts(*workers_, ms_->hyb_cpu.data(), (int) ms_->hyb_cpu.size(), n,
                                  (int) L.gu_type, (int) L.u_type, (int) L.d_type,
                                  latent_, n_ff_expert_, lat_host, 16.0f, false,
                                  cpu_dst, nullptr, nullptr, nullptr, 0.f, 0.f, true);
        if (!tmp_cpu.empty()) {
            h2d(ms_->cpu_lat, tmp_cpu.data(), tmp_cpu.size() * sizeof(float));
        }
    }

    // Run GPU cached experts in batches of kMmvqSlotsMax (32)
    if (n_gpu > 0) {
        const size_t q8_lat_b = kernels::native_q8_1_bytes(latent_);
        const size_t q8_hid_b = kernels::native_q8_1_bytes(n_ff_expert_);
        // Quantize latent_in_ in chunks if n > max_small_rows
        const int cap_q = ms_->max_small_rows;
        std::vector<uint8_t> lat_q_buf;
        if (n <= cap_q) {
            kernels::native_quantize_q8_1(latent_in_, ms_->xq_lat, latent_ * n, 1, st_);
        }
        // Clear exp_out only where needed (zeroed weights skip CPU slots cleanly, just avoid NaN * 0)
        const int route_total = n * n_used_;
        if (route_total > ms_->max_routes) {
            throw std::runtime_error("nemochonk metal hybrid: n * n_used exceeds max_routes");
        }
        zero_vram(ms_->exp_out, (size_t) route_total * (size_t) latent_ * sizeof(float));
        h2d(ms_->route_w, gpu_only_w.data(), (size_t) route_total * sizeof(float));

        for (int off = 0; off < n_gpu; off += kernels::kMmvqSlotsMax) {
            const int cnt = std::min(kernels::kMmvqSlotsMax, n_gpu - off);
            kernels::MmvqSlots up{}, dn{};
            for (int j = 0; j < cnt; ++j) {
                const int idx = off + j;
                const int tok = ms_->hyb_g_tok[(size_t) idx];
                const int e = ms_->hyb_g_exp[(size_t) idx];
                if (n > cap_q) {
                    kernels::native_quantize_q8_1(latent_in_ + (size_t) tok * (size_t) latent_,
                                                  (uint8_t*) ms_->xq_lat + (size_t) j * q8_lat_b, latent_, 1, st_);
                    up.x[j] = (const uint8_t*) ms_->xq_lat + (size_t) j * q8_lat_b;
                } else {
                    up.x[j] = (const uint8_t*) ms_->xq_lat + (size_t) tok * q8_lat_b;
                }
                up.w[j] = L.slot[(size_t) e];
                up.y[j] = ms_->mid_f32 + (size_t) j * (size_t) n_ff_expert_;
            }
            if (!(cnt > 1 && kernels::native_mmvq_slots((int) L.gu_type, up, cnt, latent_, n_ff_expert_, st_))) {
                for (int j = 0; j < cnt; ++j)
                    kernels::native_mmvq((int) L.gu_type, up.w[j], up.x[j], up.y[j], latent_, n_ff_expert_, 1, st_);
            }
            nemochonk_metal::sqrelu_clamp(ms_->mid_f32, nullptr, nullptr, ms_->dec_hid_q8,
                                          cnt * n_ff_expert_, 16.0f, st_);
            for (int j = 0; j < cnt; ++j) {
                const int idx = off + j;
                const int tok = ms_->hyb_g_tok[(size_t) idx];
                const int k = ms_->hyb_g_k[(size_t) idx];
                const int e = ms_->hyb_g_exp[(size_t) idx];
                dn.w[j] = (const uint8_t*) L.slot[(size_t) e] + L.gu2();
                dn.x[j] = (const uint8_t*) ms_->dec_hid_q8 + (size_t) j * q8_hid_b;
                dn.y[j] = ms_->exp_out + ((size_t) tok * (size_t) n_used_ + (size_t) k) * (size_t) latent_;
            }
            if (!(cnt > 1 && kernels::native_mmvq_slots((int) L.d_type, dn, cnt, n_ff_expert_, latent_, st_))) {
                for (int j = 0; j < cnt; ++j)
                    kernels::native_mmvq((int) L.d_type, dn.w[j], dn.x[j], dn.y[j], n_ff_expert_, latent_, 1, st_);
            }
        }
    }

    nemochonk_metal::moe_combine_norm(
        n_gpu > 0 ? ms_->exp_out : nullptr,
        n_gpu > 0 ? ms_->route_w : nullptr,
        cpu_any ? ms_->cpu_lat : nullptr,
        fp(B.routed_norm), latent_out_, nullptr, nullptr,
        latent_, n_used_, n, rms_eps_, st_);
    lin(B.latent_up, latent_out_, h_, n);
}

void Nemochonk::metal_layer_head(Layer& L, int il, int n) {
    if (n <= 0) return;
    Block& B = blocks_[(size_t) il];
    const bool use_a10 = (n <= ms_->max_a10_rows);
    if (il == lo_ || !whole_rec_) ms_->pending_hc3 = {};
    const MetalState::PendingHc3 prev_hc3 = ms_->pending_hc3;
    ms_->pending_hc3 = {};

    bool mixer_needs_q8 = false;
    if (B.mixer == Mixer::kGdp) {
        const MatOut p[6] = {
            {&B.wq, gdp_q_}, {&B.wk, gdp_k_}, {&B.wv, gdp_v_},
            {&B.wg, gdp_gate_}, {&B.alpha, gdp_alpha_}, {&B.beta, gdp_beta_},
        };
        mixer_needs_q8 = metal_group_needs_q8(p, 6, n_embd_, n);
    } else if (B.mixer == Mixer::kAttn) {
        const MatOut p[5] = {
            {&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_}, {&B.idx_proj, idx_w_},
        };
        mixer_needs_q8 = metal_group_needs_q8(p, 5, n_embd_, n);
    }

    if (B.ffn == Ffn::kMoe) {
        const MatOut rl_m[2] = {{&L.gate_inp, rl_}, {&B.latent_down, latent_in_}};
        const bool short_needs_q8 = metal_group_needs_q8(rl_m, 2, n_embd_, n);
        nemochonk_metal::hc3_pre_norm(
            r_, fp(B.hc_attn_read), fp(L.attn_norm), fp(B.hc_moe_read), fp(B.ffn_pre_exp_norm),
            xn_, use_a10 ? ms_->xh_main : nullptr, mixer_needs_q8 ? xq_ : nullptr,
            shortcut_, use_a10 ? ms_->xh_short : nullptr, short_needs_q8 ? ms_->xq_short : nullptr,
            n_embd_, n, rms_eps_, st_,
            prev_hc3.mix, prev_hc3.ww, prev_hc3.upd, prev_hc3.extra);
        // Queue router logits (Apple10 router_a10_v3 when F32/BF16!), latent_down (from xh_short),
        // AND mixer input projections (from xh_main) inside ONE ParallelScope for full 64-core saturation!
        const bool use_r_a10 = use_a10 && L.gate_inp.scale == 1.0f &&
                               metal_router_a10_fits((int) L.gate_inp.type, n_embd_, n_expert_, n);
        if (use_a10) {
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
            if (use_r_a10) {
                if (!metal_router_a10_shgate(L.gate_inp.p, L.gate_inp.type == kTypeBF16, nullptr,
                                             ms_->xh_short, shortcut_, rl_, nullptr, n_embd_, n_expert_, n, st_)) {
                    lin(L.gate_inp, shortcut_, rl_, n);
                }
                const MatOut ld_m[1] = {{&B.latent_down, latent_in_}};
                metal_lin_group(ld_m, 1, n_embd_, shortcut_, ms_->xh_short, short_needs_q8 ? ms_->xq_short : nullptr, n);
            } else {
                metal_lin_group(rl_m, 2, n_embd_, shortcut_, ms_->xh_short, short_needs_q8 ? ms_->xq_short : nullptr, n);
            }
            if (B.mixer == Mixer::kGdp) {
                const MatOut proj[6] = {
                    {&B.wq, gdp_q_}, {&B.wk, gdp_k_}, {&B.wv, gdp_v_},
                    {&B.wg, gdp_gate_}, {&B.alpha, gdp_alpha_}, {&B.beta, gdp_beta_},
                };
                metal_lin_group(proj, 6, n_embd_, xn_, ms_->xh_main, mixer_needs_q8 ? xq_ : nullptr, n);
                ms_->mixer_proj_done = true;
            } else if (B.mixer == Mixer::kAttn) {
                const int dense = (int) std::clamp<int64_t>((int64_t) idx_top_k_ - pos_, 0, n);
                const bool need_idx = (dense < n);
                if (need_idx) {
                    const MatOut proj[5] = {
                        {&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_}, {&B.idx_proj, idx_w_},
                    };
                    metal_lin_group(proj, 5, n_embd_, xn_, ms_->xh_main, mixer_needs_q8 ? xq_ : nullptr, n);
                } else {
                    const MatOut proj[4] = {
                        {&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_},
                    };
                    metal_lin_group(proj, 4, n_embd_, xn_, ms_->xh_main, mixer_needs_q8 ? xq_ : nullptr, n);
                }
                ms_->mixer_proj_done = true;
            }
        } else {
            metal_lin_group(rl_m, 2, n_embd_, shortcut_, nullptr, short_needs_q8 ? ms_->xq_short : nullptr, n);
        }
    } else {
        nemochonk_metal::hc3_pre_norm(
            r_, fp(B.hc_attn_read), fp(L.attn_norm), nullptr, nullptr,
            xn_, use_a10 ? ms_->xh_main : nullptr, mixer_needs_q8 ? xq_ : nullptr,
            nullptr, nullptr, nullptr,
            n_embd_, n, rms_eps_, st_,
            prev_hc3.mix, prev_hc3.ww, prev_hc3.upd, prev_hc3.extra);
    }

    if (B.mixer == Mixer::kGdp) {
        metal_gdp_layer(B, il, n);
    } else {
        metal_attn_layer(B, il, n, pos_);
    }

    const bool defer_hc3_write = whole_rec_ && (il + 1 < hi_) && !opt_.dump;
    if (B.ffn == Ffn::kNone) {
        if (defer_hc3_write) {
            ms_->pending_hc3 = {fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, nullptr};
        } else {
            nemochonk_metal::hc3_write(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, nullptr, n_embd_, n, st_);
        }
        return;
    }

    bool ffn_needs_q8 = false;
    if (B.ffn == Ffn::kDense) {
        const MatOut up_m[1] = {{&B.ffn_up, h_}};
        ffn_needs_q8 = metal_group_needs_q8(up_m, 1, n_embd_, n);
    } else {
        const MatOut sh_u[1] = {{&L.sh_up, h_}};
        ffn_needs_q8 = metal_group_needs_q8(sh_u, 1, n_embd_, n);
    }
    nemochonk_metal::hc3_write_ffn_norm(
        r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, fp(B.hc_ffn_read), fp(L.ffn_norm),
        xn_, use_a10 ? ms_->xh_main : nullptr, ffn_needs_q8 ? xq_ : nullptr,
        n_embd_, n, rms_eps_, st_);

    if (B.ffn == Ffn::kDense) {
        metal_dense_ffn(B, il, n);
        if (defer_hc3_write) {
            ms_->pending_hc3 = {fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, nullptr};
        } else {
            nemochonk_metal::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, nullptr, n_embd_, n, st_);
        }
    } else {
        metal_moe_ffn(B, il, n);
        if (defer_hc3_write) {
            ms_->pending_hc3 = {fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, h_};
        } else {
            nemochonk_metal::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, h_, n_embd_, n, st_);
        }
    }
}

void Nemochonk::metal_output_rows(int first, int rows, float* h) {
    nemochonk_metal::hc3_head_norm(
        r_ + (size_t) first * (size_t) streams() * (size_t) n_embd_,
        fp(hc_head_read_), fp(out_norm_), h, nullptr, nullptr, n_embd_, rows, rms_eps_, st_);
}

const void* Nemochonk::metal_output_rows_q8(int first, int rows, float* h, void* xq_out) {
    // When output.weight is repacked as TileQ8_0_K8 and simt_k8/dense_a10 fits, skip Q8_1 quantization
    // so Engine::lin(output_, ...) hits 128-bit coalesced TileQ8_0_K8 simt_k8 / dense_a10 directly!
    const bool head_k8_simt = ms_ && ms_->output_k8_ptr == output_.p && opt_.metal_optimize &&
                              (metal_dense_simt_k8_fits((int) output_.type, output_.p, output_.n_in, output_.n_out, rows) ||
                               metal_dense_a10_fits((int) output_.type, output_.n_in, output_.n_out, rows));
    void* q8_dst = (!head_k8_simt && !float_mat(output_.type) && xq_out) ? xq_out : nullptr;
    nemochonk_metal::hc3_head_norm(
        r_ + (size_t) first * (size_t) streams() * (size_t) n_embd_,
        fp(hc_head_read_), fp(out_norm_), h, nullptr, q8_dst, n_embd_, rows, rms_eps_, st_);
    return q8_dst;
}

bool Nemochonk::metal_bitplane_picks_ready() const noexcept {
    return ms_ && ms_->head_screen && !opt_.dump && !next_ && opt_.metal_optimize &&
           output_.p && output_.type == 8u && output_.n_out == ms_->head_screen_rows &&
           ms_->head_screen_rows == n_vocab_;
}

bool Nemochonk::metal_try_bitplane_picks(const float* h, int rows, Likeliest* out) {
    if (!metal_bitplane_picks_ready() || !h || !out || rows < 1 || rows > 16) return false;
    nemochonk_metal::head_screen_top1(
        output_.p, ms_->head_screen, h, ms_->head_screen_cand, ms_->head_screen_part,
        nullptr, out, n_embd_, output_.n_out, ms_->head_screen_is_k8, output_.scale, st_, rows);
    return true;
}

bool Nemochonk::metal_mtp_chain_at_once() const noexcept {
    return ms_ && opt_.metal_optimize && mtp_chain_env_on() && draft_ && !block_guess_ && all_cached() &&
           opt_.graphs && d_tok_embd_ && !basinkv_on() && !opt_.dump && opt_.batch == 0 &&
           !split_ && !next_ && !pass_ && opt_.window > 1 &&
           ms_->d_mtp_tok && ms_->d_mtp_block && ms_->d_mtp_at && h_block_;
}

bool Nemochonk::metal_pick_guess(Likeliest* out) {
    if (!ms_ || !ms_->head_screen_picked || !ms_->d_mtp_block || !out) return false;
    ms_->head_screen_picked = false;
    copy2(ms_->d_mtp_block, out, 2, nullptr, nullptr, 0, st_);
    return true;
}

bool Nemochonk::metal_try_mtp_chain_draft(int32_t token, int i, float* prob, int32_t* out_tok) {
    auto fallback = [&]() -> bool {
        if (i == 0) block_n_ = 1;
        return false;
    };
    if (!ms_ || !opt_.metal_optimize || !mtp_chain_env_on() || !draft_ || block_guess_ || !all_cached() ||
        bell_ || !opt_.graphs || !d_tok_embd_ || basinkv_on() || opt_.dump || opt_.batch != 0 ||
        split_ || next_ || pass_ || !ms_->d_mtp_tok || !ms_->d_mtp_block || !ms_->d_mtp_at || !h_block_ ||
        prompt_lent_ || work_lent_) {
        return fallback();
    }
    if (i > 0) {
        if (ahead_pos_ == pos_ && ms_->mtp_chain_pos == pos_ && ms_->mtp_chain_bound == bound_ &&
            i < ms_->mtp_chain_n && token == h_block_[i - 1].token) {
            *prob = h_block_[i].prob;
            *out_tok = h_block_[i].token;
            return true;
        }
        return false;
    }

    const int max_room = (int) std::min<int64_t>({(int64_t) mtp_chain_k_env(), (int64_t) (opt_.window - 1),
                                                  opt_.max_context - pos_});
    if (max_room < 1 || max_room > 7) return fallback();
    if (metal_head_key(n_layer_, 1) != metal_head_key(n_layer_, max_room)) return fallback();
    for (int j = 0; j < max_room; ++j) {
        if (image_at(pos_ + j)) return fallback();
    }

    auto* tok_hv = static_cast<int32_t*>(gpu::host_view(ms_->d_mtp_tok));
    auto* blk_hv = static_cast<const Likeliest*>(gpu::host_view(ms_->d_mtp_block));
    auto* at_hv = static_cast<long long*>(gpu::host_view(ms_->d_mtp_at));
    if (!tok_hv || !blk_hv || !at_hv) return fallback();

    cover(pos_ + max_room);
    metal_sync_layer_slots(n_layer_);

    sync_st("nemo mtp chain prep");
    tok_hv[0] = token;
    for (int j = 0; j < max_room; ++j) {
        at_hv[2 * j] = pos_ + j;
        at_hv[2 * j + 1] = 0;
    }

    const int dr = draft_rows();
    const bool use_screen = (ms_->head_screen != nullptr && dr == ms_->head_screen_rows);
    const std::vector<int> key{bound_, max_room, metal_head_key(n_layer_, 1), dr, use_screen ? 1 : 0};
    auto it = ms_->mtp_chain_graphs.find(key);
    void* g = (it != ms_->mtp_chain_graphs.end()) ? it->second : nullptr;

    if (!g) {
        Layer& L = layers_[(size_t) n_layer_];
        Block& B = blocks_[(size_t) n_layer_];
        float* own = hn_ + n_embd_;
        float* x = r_ + 2 * (size_t) n_embd_;
        const int at_words = 2 * (int) (sizeof(long long) / 4);
        const bool use_xh = (metal_dense_a10_enabled() || metal_dense_simt_k8_standalone_enabled());

        const MatOut dp_m[1] = {{&d_proj_, x}};
        const bool dp_q8 = metal_group_needs_q8(dp_m, 1, 2 * n_embd_, 1);
        const MatOut attn_m[5] = {
            {&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_}, {&B.idx_proj, idx_w_},
        };
        const bool attn_q8 = metal_group_needs_q8(attn_m, 5, n_embd_, 1);
        const MatOut rl_m[2] = {{&L.gate_inp, rl_}, {&B.latent_down, latent_in_}};
        const bool short_q8 = metal_group_needs_q8(rl_m, 2, n_embd_, 1);
        const MatOut sh_u[1] = {{&L.sh_up, h_}};
        const bool ffn_q8 = metal_group_needs_q8(sh_u, 1, n_embd_, 1);
        Dev head = output_;
        head.n_out = dr;
        const MatOut head_m[1] = {{&head, logits_}};
        const bool head_q8 = !use_screen && metal_group_needs_q8(head_m, 1, n_embd_, 1);
        const bool use_r_a10 = L.gate_inp.scale == 1.0f &&
                               metal_router_a10_fits((int) L.gate_inp.type, n_embd_, n_expert_, 1);

        auto cap_work = [&] {
            struct RecGuard {
                bool& rec;
                bool& whole;
                bool& mtp;
                ~RecGuard() { rec = false; whole = false; mtp = false; }
            } rg{recording_, whole_rec_, ms_->mtp_chain_rec};
            recording_ = true;
            whole_rec_ = true;
            ms_->mtp_chain_rec = true;
            for (int j = 0; j < max_room; ++j) {
                copy2(ms_->d_mtp_at + 2 * j, at_, at_words, nullptr, nullptr, 0, st_);
                q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_,
                                ms_->d_mtp_tok + j, cur_, n_embd_, 1, 1, 1.0f, st_);
                nemochonk_metal::mtp_eh_concat(
                    cur_, j == 0 ? hn_ : own, fp(d_enorm_), fp(d_hnorm_),
                    r_, use_xh ? ms_->xh_main : nullptr, dp_q8 ? xq_ : nullptr,
                    n_embd_, 1, rms_eps_, st_);
                metal_lin_group(dp_m, 1, 2 * n_embd_, r_, use_xh ? ms_->xh_main : nullptr, dp_q8 ? xq_ : nullptr, 1);

                nemochonk_metal::dual_rms_norm(
                    x, fp(L.attn_norm), fp(B.ffn_pre_exp_norm),
                    xn_, use_xh ? ms_->xh_main : nullptr, attn_q8 ? xq_ : nullptr,
                    shortcut_, use_xh ? ms_->xh_short : nullptr, short_q8 ? ms_->xq_short : nullptr,
                    n_embd_, 1, rms_eps_, st_);

                if (use_r_a10 && use_xh) {
                    gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
                    if (!metal_router_a10_shgate(L.gate_inp.p, L.gate_inp.type == kTypeBF16, nullptr,
                                                 ms_->xh_short, shortcut_, rl_, nullptr, n_embd_, n_expert_, 1, st_)) {
                        lin(L.gate_inp, shortcut_, rl_, 1);
                    }
                    const MatOut ld_m[1] = {{&B.latent_down, latent_in_}};
                    metal_lin_group(ld_m, 1, n_embd_, shortcut_, ms_->xh_short, short_q8 ? ms_->xq_short : nullptr, 1);
                } else {
                    metal_lin_group(rl_m, 2, n_embd_, shortcut_, use_xh ? ms_->xh_short : nullptr,
                                    short_q8 ? ms_->xq_short : nullptr, 1);
                }

                metal_attn_layer(B, n_layer_, 1, pos_ + j);

                nemochonk_metal::add2_rms_norm(
                    x, ao_, nullptr, fp(L.ffn_norm), xn_,
                    use_xh ? ms_->xh_main : nullptr, ffn_q8 ? xq_ : nullptr,
                    n_embd_, 1, rms_eps_, st_);

                tok_ = nullptr;
                metal_moe_ffn(B, n_layer_, 1);

                nemochonk_metal::add2_rms_norm(
                    x, fo_, h_, fp(d_head_), own,
                    (!use_screen && use_xh) ? ms_->xh_main : nullptr, head_q8 ? xq_ : nullptr,
                    n_embd_, 1, rms_eps_, st_);

                if (use_screen) {
                    nemochonk_metal::head_screen_top1(
                        output_.p, ms_->head_screen, own, ms_->head_screen_cand, ms_->head_screen_part,
                        ms_->d_mtp_tok + j + 1, ms_->d_mtp_block + j,
                        n_embd_, dr, ms_->head_screen_is_k8, head.scale, st_);
                } else {
                    metal_lin_group(head_m, 1, n_embd_, own, use_xh ? ms_->xh_main : nullptr,
                                    head_q8 ? xq_ : nullptr, 1);
                    finish_logits(logits_, 1);
                    q4_mtp_pick(logits_, dr, nullptr, ms_->d_mtp_tok + j + 1, ms_->d_mtp_block + j, st_);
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
                    ms_->mtp_chain_graphs[key] = g;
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
    if (!g) return fallback();

    on_graph_launch();
    launch_graph(g, "nemo mtp chain graph");
    sync_st("nemo mtp chain");
    for (int j = 0; j < max_room; ++j) h_block_[j] = blk_hv[j];
    block_n_ = max_room;
    ms_->mtp_chain_n = max_room;
    ms_->mtp_chain_pos = pos_;
    ms_->mtp_chain_bound = bound_;
    ahead_pos_ = pos_;
    ahead_tok_ = token;
    *prob = h_block_[0].prob;
    *out_tok = h_block_[0].token;
    return true;
}

void Nemochonk::metal_draft_step(int32_t token, int i) {
    if (ms_) ms_->head_screen_picked = false;
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);

    const bool use_xh_d = opt_.metal_optimize && (metal_dense_a10_enabled() || metal_dense_simt_k8_standalone_enabled());
    const MatOut rl_m[2] = {{&L.gate_inp, rl_}, {&B.latent_down, latent_in_}};
    const bool short_q8 = metal_group_needs_q8(rl_m, 2, n_embd_, 1);
    nemochonk_metal::add2_rms_norm(
        x, nullptr, nullptr, fp(B.ffn_pre_exp_norm), shortcut_,
        use_xh_d ? ms_->xh_short : nullptr, short_q8 ? ms_->xq_short : nullptr,
        n_embd_, 1, rms_eps_, st_);

    const bool use_r_a10 = L.gate_inp.scale == 1.0f &&
                           metal_router_a10_fits((int) L.gate_inp.type, n_embd_, n_expert_, 1);
    if (use_r_a10 && use_xh_d) {
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
        if (!metal_router_a10_shgate(L.gate_inp.p, L.gate_inp.type == kTypeBF16, nullptr,
                                     ms_->xh_short, shortcut_, rl_, nullptr, n_embd_, n_expert_, 1, st_)) {
            lin(L.gate_inp, shortcut_, rl_, 1);
        }
        const MatOut ld_m[1] = {{&B.latent_down, latent_in_}};
        metal_lin_group(ld_m, 1, n_embd_, shortcut_, ms_->xh_short, short_q8 ? ms_->xq_short : nullptr, 1);
    } else {
        metal_lin_group(rl_m, 2, n_embd_, shortcut_, use_xh_d ? ms_->xh_short : nullptr, short_q8 ? ms_->xq_short : nullptr, 1);
    }

    if (use_xh_d) {
        metal_detail::dense_a10_f32_to_half_raw(xn_, ms_->xh_main, n_embd_, st_);
    }
    metal_attn_layer(B, n_layer_, 1, pos_ + i);

    const MatOut sh_u[1] = {{&L.sh_up, h_}};
    const bool ffn_q8 = metal_group_needs_q8(sh_u, 1, n_embd_, 1);
    nemochonk_metal::add2_rms_norm(
        x, ao_, nullptr, fp(L.ffn_norm), xn_,
        use_xh_d ? ms_->xh_main : nullptr, ffn_q8 ? xq_ : nullptr,
        n_embd_, 1, rms_eps_, st_);

    tok_ = nullptr;
    metal_moe_ffn(B, n_layer_, 1);

    Dev head = output_;
    head.n_out = draft_rows();
    const bool use_screen = (!opt_.dump && ms_ && ms_->head_screen && ms_->d_mtp_block &&
                             head.n_out == ms_->head_screen_rows);
    const MatOut head_m[1] = {{&head, logits_}};
    const bool head_q8 = !use_screen && metal_group_needs_q8(head_m, 1, n_embd_, 1);
    nemochonk_metal::add2_rms_norm(
        x, fo_, h_, fp(d_head_), own,
        (!use_screen && use_xh_d) ? ms_->xh_main : nullptr, head_q8 ? xq_ : nullptr,
        n_embd_, 1, rms_eps_, st_);
    if (use_screen) {
        nemochonk_metal::head_screen_top1(
            output_.p, ms_->head_screen, own, ms_->head_screen_cand, ms_->head_screen_part,
            nullptr, ms_->d_mtp_block, n_embd_, head.n_out, ms_->head_screen_is_k8, head.scale, st_);
        ms_->head_screen_picked = true;
    } else {
        metal_lin_group(head_m, 1, n_embd_, own, use_xh_d ? ms_->xh_main : nullptr, head_q8 ? xq_ : nullptr, 1);
        finish_logits(logits_, 1);
    }
}

}  // namespace strata::poly
