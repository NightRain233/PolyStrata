// metal/src/poly/dflash2_poly.cpp - Native Metal implementation of strata::poly::DFlash2Drafter.
//
// Mirrors engine/src/poly/dflash2_poly.cu 1:1 on Apple Silicon Metal:
//   - Direct HuggingFace config.json + model.safetensors loading with load-time GPU conversion to
//     row-major planar Q8_0 (default), Q4_0, or native BF16.
//   - Zero-copy reuse of target output.weight LM head via strata::kernels::native_mmvq.
//   - Full single-stream Metal ICB graph capture for n_new = 0..8.
#include "dflash2_poly.hpp"
#include "draft_head_q4.hpp"
#include "qwen4_ple_mtp.hpp"

#include "hw_topo.hpp"
#include "launch.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

constexpr int kHd = 128;
constexpr int kAttnChunk = 64;
constexpr int kMaxAttnChunks = 33;
constexpr int kTopBlocks = 64;
constexpr int kTopK = 16;
constexpr int kTopChunkMax = 8192;

struct Df2Args {
    const void* p[14]{};
    int64_t i64[4]{};
    int n[12]{};
    float f[4]{};
};
static_assert(sizeof(Df2Args) == 208);

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline uint32_t grid_div(int64_t n, uint32_t per) {
    return n > 0 ? uint32_t((uint64_t(n) + uint64_t(per) - 1ULL) / uint64_t(per)) : 0u;
}

inline bool alloc_mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

const std::string& df2_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_DFLASH2_SOURCE);
    return src;
}

void run_df2(const char* name, const Df2Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
             gpu::metal::Resources res) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_dflash2", df2_source(), name, a, stream, groups, threads, res);
}

// ============================================================================
// Minimal zero-dependency JSON parser for config.json + safetensors header
// ============================================================================

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != kObj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    bool parse(JsonVal& out, std::string& err) {
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (i_ != s_.size()) {
            err = "unexpected trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && std::isspace((unsigned char) s_[i_])) ++i_;
    }

    bool parse_str(std::string& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size() || s_[i_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++i_;
        out.clear();
        while (i_ < s_.size() && s_[i_] != '"') {
            if (s_[i_] == '\\') {
                ++i_;
                if (i_ >= s_.size()) {
                    err = "unterminated escape";
                    return false;
                }
                const char c = s_[i_++];
                switch (c) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (i_ + 4 > s_.size()) {
                        err = "short \\u escape";
                        return false;
                    }
                    {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[i_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                        }
                        if (cp < 0x80u) out.push_back((char) cp);
                        else out.push_back('?');
                    }
                    break;
                default: out.push_back(c); break;
                }
            } else {
                out.push_back(s_[i_++]);
            }
        }
        if (i_ >= s_.size()) {
            err = "unterminated string";
            return false;
        }
        ++i_;
        return true;
    }

    bool parse_val(JsonVal& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size()) {
            err = "unexpected EOF";
            return false;
        }
        const char c = s_[i_];
        if (c == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str, err);
        }
        if (c == '{') {
            ++i_;
            out.type = JsonVal::kObj;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_str(k, err)) return false;
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != ':') {
                    err = "expected ':'";
                    return false;
                }
                ++i_;
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != '}') {
                    err = "expected '}'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (c == '[') {
            ++i_;
            out.type = JsonVal::kArr;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                return true;
            }
            while (true) {
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != ']') {
                    err = "expected ']'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            out.type = JsonVal::kBool;
            out.b = true;
            return true;
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            out.type = JsonVal::kBool;
            out.b = false;
            return true;
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            out.type = JsonVal::kNull;
            return true;
        }
        const char* start = s_.c_str() + i_;
        char* end = nullptr;
        const double d = std::strtod(start, &end);
        if (end == start) {
            err = "unexpected token in JSON";
            return false;
        }
        out.type = JsonVal::kNum;
        out.num = d;
        char* iend = nullptr;
        const long long iv = std::strtoll(start, &iend, 10);
        out.i64 = (iend == end) ? (int64_t) iv : (int64_t) std::llround(d);
        i_ = (size_t) (end - s_.c_str());
        return true;
    }
};

struct SafeTensorsFile {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t begin = 0, end = 0;
        int64_t elements() const {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            return n;
        }
    };
    std::string path;
    uint64_t data_base = 0, file_size = 0;
    std::unordered_map<std::string, Entry> tensors;

    bool open(const std::string& p, std::string& err) {
        path = p;
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "dflash2_poly: cannot open " + p;
            return false;
        }
        file_size = (uint64_t) f.tellg();
        if (file_size < 16) {
            err = "dflash2_poly: truncated safetensors file " + p;
            return false;
        }
        f.seekg(0);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20) || 8 + hdr_len > file_size) {
            err = "dflash2_poly: invalid safetensors header length in " + p;
            return false;
        }
        data_base = 8 + hdr_len;
        std::string hdr((size_t) hdr_len, '\0');
        f.read(hdr.data(), (std::streamsize) hdr_len);
        if (!f) {
            err = "dflash2_poly: truncated safetensors header in " + p;
            return false;
        }
        JsonVal root;
        std::string jerr;
        if (!JsonParser(hdr).parse(root, jerr) || root.type != JsonVal::kObj) {
            err = "dflash2_poly: malformed safetensors JSON (" + jerr + ")";
            return false;
        }
        for (const auto& [k, v] : root.obj) {
            if (k == "__metadata__") continue;
            if (v.type != JsonVal::kObj) continue;
            Entry e;
            const JsonVal* dt = v.get("dtype");
            const JsonVal* sh = v.get("shape");
            const JsonVal* off = v.get("data_offsets");
            if (!dt || dt->type != JsonVal::kStr || !sh || sh->type != JsonVal::kArr || !off ||
                off->type != JsonVal::kArr || off->arr.size() != 2) {
                err = "dflash2_poly: bad tensor metadata for " + k;
                return false;
            }
            e.dtype = dt->str;
            for (const auto& d : sh->arr) e.shape.push_back(d.i64);
            e.begin = (uint64_t) off->arr[0].i64;
            e.end = (uint64_t) off->arr[1].i64;
            if (e.end < e.begin || data_base + e.end > file_size) {
                err = "dflash2_poly: out-of-bounds offset for tensor " + k;
                return false;
            }
            tensors.emplace(k, std::move(e));
        }
        return true;
    }

    const Entry* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool read_into(std::ifstream& f, const Entry& e, std::vector<uint8_t>& buf, std::string& err) const {
        const size_t n = (size_t) (e.end - e.begin);
        buf.resize(n);
        f.seekg((std::streamoff) (data_base + e.begin));
        if (n > 0) f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) n);
        if (!f) {
            err = "dflash2_poly: failed reading tensor payload from " + path;
            return false;
        }
        return true;
    }
};

}  // namespace

// ============================================================================
// DFlash2Drafter::Impl
// ============================================================================

struct DFlash2Drafter::Impl {
    struct MatSlot {
        size_t off = 0;
        int n_out = 0;
        int n_in = 0;
        WeightQuant fmt = WeightQuant::kQ8_0;
    };

    struct LayerWeights {
        MatSlot q_proj, k_proj, v_proj, o_proj;
        MatSlot gate_proj, up_proj, down_proj;
        MatSlot attn_conv_proj, mlp_conv_proj;
        const float* input_norm = nullptr;
        const float* post_attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* attn_conv_base = nullptr;
        const float* mlp_conv_base = nullptr;
    };

    struct CtxBatch {
        static constexpr int kB = 256;
        int32_t* pos = nullptr;
        float* rt = nullptr;
        uint8_t* xqc = nullptr;
        float* xdc = nullptr;
        float* fcy = nullptr;
        float* hctx = nullptr;
        float* kc = nullptr;
        float* vc = nullptr;
    };

    Config cfg;
    WeightQuant wquant = WeightQuant::kQ8_0;
    bool cb_q4 = false;
    bool loaded = false;
    bool bound_embed = false;
    bool bound_head = false;
    bool graphs_on = true;
    int device = -1;
    uint64_t vram = 0;
    int ndraft = 7;

    uint8_t* blob = nullptr;
    MatSlot fc_w;
    MatSlot sel_proj_w;
    const float* hidden_norm = nullptr;
    const float* final_norm = nullptr;
    const uint16_t* pred_cb = nullptr;
    const uint16_t* succ_cb = nullptr;
    std::vector<LayerWeights> layers;

    enum class EmbedKind { kNone, kDeviceBuf, kCallback, kHostFn };
    EmbedKind embed_kind = EmbedKind::kNone;
    const void* tok_embd_dev = nullptr;
    uint32_t tok_embd_type = 0;
    int64_t tok_embd_vocab = 0;
    EmbedFn embed_fn;
    HostEmbedFn host_embed_fn;
    float* mask_emb_dev = nullptr;
    float* h_anchor_emb = nullptr;
    float* m_anchor_emb = nullptr;

    const void* head_w = nullptr;
    uint32_t head_type = 0;
    int64_t n_dvocab = 0;
    float head_scale = 1.0f;
    bool head_indexed = false;
    int32_t* dvocab = nullptr;
    uint8_t* dhead = nullptr;
    size_t dvocab_bytes = 0;
    size_t dhead_bytes = 0;
    size_t logits_bytes = 0;

    cudaStream_t cs = nullptr;
    cudaStream_t commit_cs = nullptr;
    cudaEvent_t ev_commit_done = nullptr;
    cudaEvent_t ev_a = nullptr;
    cudaEvent_t ev_b = nullptr;
    bool timing = false;
    bool ctx_pending = false;
    bool early_inflight = false;
    bool launched = false;
    Clock::time_point launch_t0{};

    cudaGraphExec_t exec[kMaxRows + 1] = {};
    const float* graph_taps = nullptr;
    cudaGraphExec_t commit_exec[kLandingRows + 1] = {};
    const float* commit_taps = nullptr;
    cudaGraphExec_t fused_exec[kMaxRows + 1] = {};
    const float* fused_taps = nullptr;
    cudaGraphExec_t fused_tree_exec = nullptr;
    cudaGraphExec_t exec_chain = nullptr;

    int32_t* d_meta = nullptr;
    int32_t* h_meta = nullptr;
    int32_t* m_meta = nullptr;
    int32_t* d_cmeta = nullptr;
    int32_t* h_cmeta = nullptr;
    int32_t* m_cmeta = nullptr;
    int32_t* h_out = nullptr;
    int32_t* out_tok = nullptr;
    float* out_prob = nullptr;
    int32_t* h_acc = nullptr;
    int32_t* d_acc = nullptr;
    int32_t* d_cpath = nullptr;
    float* taps_compact = nullptr;
    bool tree_on = false;
    float tree_temp = 1.0f;
    float tree_decay = 0.96f;
    int tree_max_width = 4;
    int tree_max_nodes = 8;
    PolyTreeSpec* h_tree = nullptr;
    PolyTreeSpec* d_tree = nullptr;

    struct SlotKv {
        float* kring[8] = {};
        float* vring[8] = {};
        int64_t* tag = nullptr;
        int32_t epoch = 0;
        bool owned = false;
    };

    struct BatchGraphKey {
        int n_reqs = 0;
        int nd = 0;
        uint32_t head_type = 0;
        bool head_indexed = false;
        int64_t n_dvocab = 0;
        int embed_kind = 0;
        int slots[kMaxBatchReqs] = {};
        bool operator==(const BatchGraphKey& o) const noexcept {
            if (n_reqs != o.n_reqs || nd != o.nd || head_type != o.head_type ||
                head_indexed != o.head_indexed || n_dvocab != o.n_dvocab || embed_kind != o.embed_kind)
                return false;
            for (int i = 0; i < n_reqs; ++i) {
                if (slots[i] != o.slots[i]) return false;
            }
            return true;
        }
    };

    struct BatchGraphEntry {
        BatchGraphKey key{};
        cudaGraphExec_t exec = nullptr;
        uint64_t last_use = 0;
    };

    struct BatchWork {
        static constexpr int kMaxBatchGraphs = 8;
        int cap_reqs = 0;
        uint64_t vram_bytes = 0;
        BatchGraphEntry graphs[kMaxBatchGraphs]{};
        uint64_t graph_clock = 0;
        // Mapped host/device metadata
        int32_t* h_ctx_map = nullptr;
        int32_t* d_ctx_map = nullptr;
        int32_t* h_ctx_pos = nullptr;
        int32_t* d_ctx_pos = nullptr;
        int32_t* h_blk_pos = nullptr;
        int32_t* d_blk_pos = nullptr;
        int32_t* h_blk_tok = nullptr;
        int32_t* d_blk_tok = nullptr;
        int32_t* h_slot_meta = nullptr;   // [cap_reqs * 4]: anchor, s, epoch, 0
        int32_t* d_slot_meta = nullptr;
        int32_t* h_out = nullptr;         // [cap_reqs * 32]: 16 toks + 16 probs per req
        int32_t* d_out = nullptr;
        float* h_anchors = nullptr;       // [cap_reqs * N] (allocated only for kHostFn)
        float* m_anchors = nullptr;
        // Device scratch (context up to kBatchLandingRows, block up to cap_reqs * B, head up to cap_reqs * kMaxDrafts)
        float* ctx_taps = nullptr;
        float* rt_ctx = nullptr;
        uint8_t* xqc = nullptr;
        float* xdc = nullptr;
        float *fcy = nullptr, *hctx = nullptr, *kc = nullptr, *vc = nullptr;
        float* rt_blk = nullptr;
        uint8_t* xqp = nullptr;
        float* xdp = nullptr;
        float *h = nullptr, *xn = nullptr, *xc = nullptr, *dyn = nullptr;
        float *q = nullptr, *qn = nullptr, *k = nullptr, *v = nullptr, *kblk = nullptr;
        float *ao = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *swi = nullptr, *mlp = nullptr;
        float *part = nullptr, *fn = nullptr, *fn_mask = nullptr;
        uint8_t* xq_head = nullptr;
        float *logits = nullptr, *topval = nullptr, *hsel = nullptr;
        int32_t* toptok = nullptr;
        uint32_t* topscratch = nullptr;
    };

    float* landing = nullptr;
    float* batch_landing_buf = nullptr;
    float* kring[8] = {};
    float* vring[8] = {};
    float* spec_k[8] = {};
    float* spec_v[8] = {};
    bool chain_on = true;
    int64_t* tag = nullptr;
    int32_t epoch = 0;
    SlotKv extra_slots[kMaxBatchSlots]{};
    BatchWork* batch_work = nullptr;

    float* rope_inv_hi = nullptr;   // [64]
    float* rope_inv_lo = nullptr;   // [64]
    float* rt_ctx = nullptr;        // [kMaxRows * 128]
    float* rt_blk = nullptr;        // rt_ctx + kMaxRows * 128

    uint8_t* xq_head = nullptr;
    uint8_t* xqp = nullptr;
    float* xdp = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;

    float *fcy = nullptr, *hctx = nullptr, *kc = nullptr, *vc = nullptr;
    float *h = nullptr, *xn = nullptr, *xc = nullptr, *dyn = nullptr;
    float *q = nullptr, *qn = nullptr, *k = nullptr, *v = nullptr, *kblk = nullptr;
    float *ao = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *swi = nullptr, *mlp = nullptr;
    float *part = nullptr, *fn = nullptr;
    float *logits = nullptr, *topval = nullptr, *hsel = nullptr;
    int32_t* toptok = nullptr;
    uint32_t* topscratch = nullptr;

    CtxBatch* ctx_batch = nullptr;

    void drop_batch_graphs() {
        if (!batch_work) return;
        for (auto& g : batch_work->graphs) {
            if (g.exec) {
                cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
            }
            g.key = BatchGraphKey{};
            g.last_use = 0;
        }
        batch_work->graph_clock = 0;
    }

    void drop_graphs() {
        drop_batch_graphs();
        for (auto& e : exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        graph_taps = nullptr;
        for (auto& e : commit_exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        commit_taps = nullptr;
        for (auto& e : fused_exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        fused_taps = nullptr;
        if (fused_tree_exec) {
            cudaGraphExecDestroy(fused_tree_exec);
            fused_tree_exec = nullptr;
        }
        if (exec_chain) {
            cudaGraphExecDestroy(exec_chain);
            exec_chain = nullptr;
        }
    }

    void free_ctx_batch() {
        if (!ctx_batch) return;
        auto* cb = ctx_batch;
        ctx_batch = nullptr;
        auto fr = [](void* p) { if (p) cudaFree(p); };
        fr(cb->pos);
        fr(cb->rt);
        fr(cb->xqc);
        fr(cb->xdc);
        fr(cb->fcy);
        fr(cb->hctx);
        fr(cb->kc);
        fr(cb->vc);
        delete cb;
    }

    void free_extra_slots() {
        auto fr = [](void* p) { if (p) cudaFree(p); };
        for (int s = 1; s < kMaxBatchSlots; ++s) {
            if (!extra_slots[s].owned) continue;
            for (int l = 0; l < 8; ++l) {
                fr(extra_slots[s].kring[l]); extra_slots[s].kring[l] = nullptr;
                fr(extra_slots[s].vring[l]); extra_slots[s].vring[l] = nullptr;
            }
            fr(extra_slots[s].tag); extra_slots[s].tag = nullptr;
            extra_slots[s].epoch = 0;
            extra_slots[s].owned = false;
        }
    }

    void free_batch_work() {
        if (!batch_work) return;
        drop_batch_graphs();
        auto* bw = batch_work;
        batch_work = nullptr;
        if (vram >= bw->vram_bytes) vram -= bw->vram_bytes;
        auto fr = [](void* p) { if (p) cudaFree(p); };
        auto frh = [](void* p) { if (p) cudaFreeHost(p); };
        frh(bw->h_ctx_map);
        frh(bw->h_ctx_pos);
        frh(bw->h_blk_pos);
        frh(bw->h_blk_tok);
        frh(bw->h_slot_meta);
        frh(bw->h_out);
        frh(bw->h_anchors);
        fr(bw->ctx_taps); fr(bw->rt_ctx); fr(bw->xqc); fr(bw->xdc);
        fr(bw->fcy); fr(bw->hctx); fr(bw->kc); fr(bw->vc);
        fr(bw->rt_blk); fr(bw->xqp); fr(bw->xdp);
        fr(bw->h); fr(bw->xn); fr(bw->xc); fr(bw->dyn);
        fr(bw->q); fr(bw->qn); fr(bw->k); fr(bw->v); fr(bw->kblk);
        fr(bw->ao); fr(bw->o); fr(bw->gate); fr(bw->up); fr(bw->swi); fr(bw->mlp);
        fr(bw->part); fr(bw->fn); fr(bw->fn_mask);
        fr(bw->xq_head); fr(bw->logits); fr(bw->topval); fr(bw->hsel);
        fr(bw->toptok); fr(bw->topscratch);
        delete bw;
    }

    float* slot_kring(int slot, int l) { return (slot == 0) ? kring[l] : extra_slots[slot].kring[l]; }
    float* slot_vring(int slot, int l) { return (slot == 0) ? vring[l] : extra_slots[slot].vring[l]; }
    int64_t* slot_tag(int slot) { return (slot == 0) ? tag : extra_slots[slot].tag; }
    int32_t& slot_epoch(int slot) { return (slot == 0) ? epoch : extra_slots[slot].epoch; }

    bool ensure_slot(int slot, std::string& err) {
        if (slot < 0 || slot >= kMaxBatchSlots) {
            err = "dflash2_poly: slot index out of range";
            return false;
        }
        if (slot == 0 || extra_slots[slot].owned) return true;
        SlotKv& sk = extra_slots[slot];
        const size_t ring_elems = size_t(kRing) * size_t(cfg.num_kv_heads) * size_t(kHd);
        const size_t ring_bytes = ring_elems * sizeof(float);
        const size_t tag_bytes = size_t(kRing) * sizeof(int64_t);
        size_t added = 0;
        bool ok = (cudaMalloc((void**) &sk.tag, tag_bytes) == cudaSuccess);
        if (ok) added += tag_bytes;
        for (int l = 0; ok && l < cfg.num_layers; ++l) {
            ok = (cudaMalloc((void**) &sk.kring[l], ring_bytes) == cudaSuccess) &&
                 (cudaMalloc((void**) &sk.vring[l], ring_bytes) == cudaSuccess);
            if (ok) added += 2u * ring_bytes;
        }
        if (!ok) {
            for (int l = 0; l < cfg.num_layers; ++l) {
                if (sk.kring[l]) { cudaFree(sk.kring[l]); sk.kring[l] = nullptr; }
                if (sk.vring[l]) { cudaFree(sk.vring[l]); sk.vring[l] = nullptr; }
            }
            if (sk.tag) { cudaFree(sk.tag); sk.tag = nullptr; }
            err = "dflash2_poly: failed allocating KV ring for batch slot " + std::to_string(slot);
            return false;
        }
        cudaMemset(sk.tag, 0xff, tag_bytes);
        for (int l = 0; l < cfg.num_layers; ++l) {
            cudaMemset(sk.kring[l], 0, ring_bytes);
            cudaMemset(sk.vring[l], 0, ring_bytes);
        }
        sk.epoch = 0;
        sk.owned = true;
        vram += added;
        return true;
    }

    bool ensure_batch_work(int n_reqs, std::string& err) {
        if (n_reqs < 1 || n_reqs > kMaxBatchReqs) {
            err = "dflash2_poly: draft_batch n_reqs out of range";
            return false;
        }
        if (batch_work && batch_work->cap_reqs >= n_reqs) {
            if (embed_kind == EmbedKind::kHostFn && !batch_work->h_anchors) {
                void *hd = nullptr, *dd = nullptr;
                const size_t ab = size_t(batch_work->cap_reqs) * size_t(cfg.hidden_size) * sizeof(float);
                if (!alloc_mapped(ab, &hd, &dd)) {
                    err = "dflash2_poly: batch host anchor alloc failed";
                    return false;
                }
                batch_work->h_anchors = static_cast<float*>(hd);
                batch_work->m_anchors = static_cast<float*>(dd);
            }
            return true;
        }
        if (batch_work) {
            if (cs) cudaStreamSynchronize(cs);
            free_batch_work();
        }
        const int cap = std::min(kMaxBatchReqs, std::max(4, n_reqs));
        auto* bw = new BatchWork();
        bw->cap_reqs = cap;

        const size_t N = size_t(cfg.hidden_size);
        const size_t I = size_t(cfg.intermediate_size);
        const size_t HQ = size_t(cfg.num_heads) * size_t(kHd);
        const size_t KV = size_t(cfg.num_kv_heads) * size_t(kHd);
        const size_t TAP_N = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        const size_t DYN_R = 2u * size_t(cfg.conv_kernel_size) * (N / size_t(cfg.conv_group_size));
        const size_t R = size_t(cfg.selector_rank);
        const size_t B = size_t(cfg.block_size);
        const size_t cap_ctx = size_t(kBatchLandingRows);
        const size_t cap_M = size_t(cap) * B;
        const size_t cap_D = size_t(cap) * size_t(kMaxDrafts);
        const size_t max_k_act = std::max({N, I, HQ});
        const size_t n_tiles = size_t(cfg.num_kv_heads) * size_t((cfg.num_heads / cfg.num_kv_heads) / 4);
        const size_t part_per_req = size_t(kMaxAttnChunks) * n_tiles * 32u * 130u;

        auto dev = [&](auto** p, size_t cnt) -> bool {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            const size_t bytes = cnt * sizeof(T);
            if (cudaMalloc((void**) p, bytes) != cudaSuccess) return false;
            bw->vram_bytes += bytes;
            return true;
        };
        auto map_alloc = [&](auto** hp, auto** dp, size_t cnt) -> bool {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*hp)>>;
            void *hd = nullptr, *dd = nullptr;
            if (!alloc_mapped(cnt * sizeof(T), &hd, &dd)) return false;
            *hp = static_cast<T*>(hd);
            *dp = static_cast<T*>(dd);
            return true;
        };

        bool ok =
            map_alloc(&bw->h_ctx_map, &bw->d_ctx_map, cap_ctx) &&
            map_alloc(&bw->h_ctx_pos, &bw->d_ctx_pos, cap_ctx) &&
            map_alloc(&bw->h_blk_pos, &bw->d_blk_pos, cap_M) &&
            map_alloc(&bw->h_blk_tok, &bw->d_blk_tok, cap_M) &&
            map_alloc(&bw->h_slot_meta, &bw->d_slot_meta, size_t(cap) * 4u) &&
            map_alloc(&bw->h_out, &bw->d_out, size_t(cap) * 32u) &&
            (embed_kind != EmbedKind::kHostFn || map_alloc(&bw->h_anchors, &bw->m_anchors, size_t(cap) * N)) &&
            dev(&bw->ctx_taps, cap_ctx * TAP_N) &&
            dev(&bw->rt_ctx, cap_ctx * 128u) &&
            dev(&bw->xqc, cap_ctx * TAP_N + 4096u) &&
            dev(&bw->xdc, cap_ctx * (TAP_N / 32u) + 64u) &&
            dev(&bw->fcy, cap_ctx * N) &&
            dev(&bw->hctx, cap_ctx * N) &&
            dev(&bw->kc, cap_ctx * KV) &&
            dev(&bw->vc, cap_ctx * KV) &&
            dev(&bw->rt_blk, cap_M * 128u) &&
            dev(&bw->xqp, cap_M * max_k_act + 4096u) &&
            dev(&bw->xdp, cap_M * (max_k_act / 32u) + 64u) &&
            dev(&bw->h, cap_M * N) &&
            dev(&bw->xn, cap_M * N) &&
            dev(&bw->xc, cap_M * N) &&
            dev(&bw->dyn, cap_M * DYN_R) &&
            dev(&bw->q, cap_M * HQ) &&
            dev(&bw->qn, cap_M * HQ) &&
            dev(&bw->k, cap_M * KV) &&
            dev(&bw->v, cap_M * KV) &&
            dev(&bw->kblk, cap_M * KV) &&
            dev(&bw->ao, cap_M * HQ) &&
            dev(&bw->o, cap_M * N) &&
            dev(&bw->gate, cap_M * I) &&
            dev(&bw->up, cap_M * I) &&
            dev(&bw->swi, cap_M * I) &&
            dev(&bw->mlp, cap_M * N) &&
            dev(&bw->part, size_t(cap) * part_per_req) &&
            dev(&bw->fn, cap_M * N) &&
            dev(&bw->fn_mask, cap_D * N) &&
            dev(&bw->xq_head, kernels::native_q8_1_bytes((int) N, (int) cap_D) + 4096u) &&
            dev(&bw->logits, cap_D * size_t(n_dvocab)) &&
            dev(&bw->topscratch, cap_D * size_t(kTopBlocks) * size_t(kTopK) * 2u) &&
            dev(&bw->topval, cap_D * size_t(kTopK)) &&
            dev(&bw->toptok, cap_D * size_t(kTopK)) &&
            dev(&bw->hsel, cap_D * R);

        if (!ok) {
            batch_work = bw;
            vram += bw->vram_bytes;
            free_batch_work();
            err = "dflash2_poly: failed allocating BatchWork scratch";
            return false;
        }
        vram += bw->vram_bytes;
        batch_work = bw;
        return true;
    }

    void sync_all_streams() {
        if (commit_cs) (void) cudaStreamSynchronize(commit_cs);
        early_inflight = false;
        if (cs) (void) cudaStreamSynchronize(cs);
        ctx_pending = false;
        launched = false;
    }

    void release_all() {
        if (device < 0) return;
        sync_all_streams();
        drop_graphs();
        free_ctx_batch();
        free_batch_work();
        free_extra_slots();
        auto fr = [](void* p) { if (p) cudaFree(p); };
        fr(blob); blob = nullptr;
        fr(mask_emb_dev); mask_emb_dev = nullptr;
        if (h_anchor_emb) { cudaFreeHost(h_anchor_emb); h_anchor_emb = nullptr; m_anchor_emb = nullptr; }
        fr(dvocab); dvocab = nullptr;
        fr(dhead); dhead = nullptr;
        fr(d_meta); d_meta = nullptr;
        if (h_meta) { cudaFreeHost(h_meta); h_meta = nullptr; m_meta = nullptr; }
        fr(d_cmeta); d_cmeta = nullptr;
        if (h_cmeta) { cudaFreeHost(h_cmeta); h_cmeta = nullptr; m_cmeta = nullptr; }
        if (h_out) { cudaFreeHost(h_out); h_out = nullptr; out_tok = nullptr; out_prob = nullptr; }
        if (h_acc) { cudaFreeHost(h_acc); h_acc = nullptr; d_acc = nullptr; }
        fr(d_cpath); d_cpath = nullptr;
        fr(taps_compact); taps_compact = nullptr;
        if (h_tree) { cudaFreeHost(h_tree); h_tree = nullptr; d_tree = nullptr; }
        fr(landing); landing = nullptr;
        fr(batch_landing_buf); batch_landing_buf = nullptr;
        for (int l = 0; l < 8; ++l) {
            fr(kring[l]); kring[l] = nullptr;
            fr(vring[l]); vring[l] = nullptr;
            fr(spec_k[l]); spec_k[l] = nullptr;
            fr(spec_v[l]); spec_v[l] = nullptr;
        }
        fr(tag); tag = nullptr;
        fr(rope_inv_hi); rope_inv_hi = nullptr;
        fr(rope_inv_lo); rope_inv_lo = nullptr;
        fr(rt_ctx); rt_ctx = nullptr; rt_blk = nullptr;
        fr(xq_head); xq_head = nullptr;
        fr(xqp); xqp = nullptr;
        fr(xdp); xdp = nullptr;
        fr(xqc); xqc = nullptr;
        fr(xdc); xdc = nullptr;
        fr(fcy); fr(hctx); fr(kc); fr(vc);
        fr(h); fr(xn); fr(xc); fr(dyn);
        fr(q); fr(qn); fr(k); fr(v); fr(kblk);
        fr(ao); fr(o); fr(gate); fr(up); fr(swi); fr(mlp);
        fr(part); fr(fn); fr(logits); fr(topval); fr(hsel);
        fr(toptok); fr(topscratch);
        fcy = hctx = kc = vc = h = xn = xc = dyn = q = qn = k = v = kblk = ao = o = gate = up = swi = mlp = part = fn =
            logits = topval = hsel = nullptr;
        toptok = nullptr;
        topscratch = nullptr;
        if (commit_cs) { cudaStreamDestroy(commit_cs); commit_cs = nullptr; }
        if (ev_commit_done) { cudaEventDestroy(ev_commit_done); ev_commit_done = nullptr; }
        if (cs) { cudaStreamDestroy(cs); cs = nullptr; }
        if (ev_a) { cudaEventDestroy(ev_a); ev_a = nullptr; }
        if (ev_b) { cudaEventDestroy(ev_b); ev_b = nullptr; }
        loaded = false;
        bound_embed = false;
        bound_head = false;
        dvocab_bytes = 0;
        dhead_bytes = 0;
        logits_bytes = 0;
        device = -1;
        vram = 0;
    }

    ~Impl() { release_all(); }

    void launch_copy_meta_pair(int32_t* dst, const int32_t* src, cudaStream_t st) {
        Df2Args a;
        a.p[0] = dst;
        a.p[1] = src;
        a.n[0] = 32;
        const gpu::metal::Access modes[2] = {gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes[2] = {128, 128};
        run_df2("df2_copy_i32", a, st, {1, 1, 1}, 32, {a.p, 2, true, nullptr, modes, sizes});
    }

    void launch_copy_meta(cudaStream_t st) { launch_copy_meta_pair(d_meta, m_meta, st); }
    void launch_copy_cmeta(cudaStream_t st) { launch_copy_meta_pair(d_cmeta, m_cmeta, st); }

    void launch_rope_table(const int32_t* pos_dev, int rows, float* table_dev, cudaStream_t st) {
        Df2Args a;
        a.p[0] = pos_dev;
        a.p[1] = rope_inv_hi;
        a.p[2] = rope_inv_lo;
        a.p[3] = table_dev;
        a.n[0] = rows;
        const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes[4] = {size_t(rows) * 4u, 256u, 256u, size_t(rows) * 128u * 4u};
        run_df2("df2_rope_table", a, st, {uint32_t(rows), 1, 1}, 64, {a.p, 4, true, nullptr, modes, sizes});
    }

    void launch_quant_rows(const float* x, int K, uint8_t* xq, float* xd, int ncols, cudaStream_t st) {
        Df2Args a;
        a.p[0] = x;
        a.p[1] = xq;
        a.p[2] = xd;
        a.n[0] = K;
        const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[3] = {size_t(ncols) * size_t(K) * 4u, size_t(ncols) * size_t(K),
                                 size_t(ncols) * size_t(K >> 5) * 4u};
        run_df2("df2_quant_rows", a, st, {grid_div(K >> 5, 8), uint32_t(ncols), 1}, 256,
                {a.p, 3, true, nullptr, modes, sizes});
    }

    void launch_rms_quant(const float* hin, const float* gamma, float* xn_out, int N, float eps,
                          uint8_t* xq_out, float* xd_out, int ncols, cudaStream_t st) {
        Df2Args a;
        a.p[0] = hin;
        a.p[1] = gamma;
        a.p[2] = xn_out;
        a.p[3] = xq_out;
        a.p[4] = xd_out;
        a.n[0] = N;
        a.f[0] = eps;
        const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[5] = {size_t(ncols) * size_t(N) * 4u, size_t(N) * 4u,
                                 xn_out ? size_t(ncols) * size_t(N) * 4u : 0u,
                                 xq_out ? size_t(ncols) * size_t(N) : 0u,
                                 xd_out ? size_t(ncols) * size_t(N >> 5) * 4u : 0u};
        run_df2("df2_rms_quant", a, st, {uint32_t(ncols), 1, 1}, 256, {a.p, 5, true, nullptr, modes, sizes});
    }

    void launch_conv_quant(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                           int H, int group, float* xc_out, uint8_t* xq_out, float* xd_out, int B, cudaStream_t st,
                           int blk_sz = 0) {
        Df2Args a;
        a.p[0] = xin;
        a.p[1] = dyn_in;
        a.p[2] = base;
        a.p[3] = xc_out;
        a.p[4] = xq_out;
        a.p[5] = xd_out;
        a.n[0] = H;
        a.n[1] = group;
        a.n[2] = dyn_stride;
        a.n[3] = blk_sz;
        const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[6] = {size_t(B) * size_t(H) * 4u, size_t(B) * size_t(dyn_stride) * 4u,
                                 2u * size_t(H) * 4u,
                                 xc_out ? size_t(B) * size_t(H) * 4u : 0u,
                                 xq_out ? size_t(B) * size_t(H) : 0u,
                                 xd_out ? size_t(B) * size_t(H >> 5) * 4u : 0u};
        run_df2("df2_conv_quant", a, st, {grid_div(H >> 5, 8), uint32_t(B), 1}, 256,
                {a.p, 6, true, nullptr, modes, sizes});
    }

    void launch_conv_rms_quant(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                               float* h_rw, const float* gamma, float* xn_out, int H, int group, float eps,
                               uint8_t* xq_out, float* xd_out, int B, cudaStream_t st, int blk_sz = 0) {
        Df2Args a;
        a.p[0] = xin;
        a.p[1] = dyn_in;
        a.p[2] = base;
        a.p[3] = h_rw;
        a.p[4] = gamma;
        a.p[5] = xn_out;
        a.p[6] = xq_out;
        a.p[7] = xd_out;
        a.n[0] = H;
        a.n[1] = group;
        a.n[2] = dyn_stride;
        a.n[3] = blk_sz;
        a.f[0] = eps;
        const gpu::metal::Access modes[8] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[8] = {size_t(B) * size_t(H) * 4u, size_t(B) * size_t(dyn_stride) * 4u,
                                 2u * size_t(H) * 4u, size_t(B) * size_t(H) * 4u, size_t(H) * 4u,
                                 xn_out ? size_t(B) * size_t(H) * 4u : 0u,
                                 xq_out ? size_t(B) * size_t(H) : 0u,
                                 xd_out ? size_t(B) * size_t(H >> 5) * 4u : 0u};
        run_df2("df2_conv_rms_quant", a, st, {uint32_t(B), 1, 1}, 256, {a.p, 8, true, nullptr, modes, sizes});
    }

    void launch_swiglu_quant(const float* gin, const float* uin, int I, float* out_f,
                             uint8_t* xq_out, float* xd_out, int B, cudaStream_t st) {
        Df2Args a;
        a.p[0] = gin;
        a.p[1] = uin;
        a.p[2] = out_f;
        a.p[3] = xq_out;
        a.p[4] = xd_out;
        a.n[0] = I;
        const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[5] = {size_t(B) * size_t(I) * 4u, size_t(B) * size_t(I) * 4u,
                                 out_f ? size_t(B) * size_t(I) * 4u : 0u,
                                 xq_out ? size_t(B) * size_t(I) : 0u,
                                 xd_out ? size_t(B) * size_t(I >> 5) * 4u : 0u};
        run_df2("df2_swiglu_quant", a, st, {grid_div(I >> 5, 8), uint32_t(B), 1}, 256,
                {a.p, 5, true, nullptr, modes, sizes});
    }

    void launch_gemm(const MatSlot* const* mats, float* const* outs, int n_mats, const float* f32_in,
                     const uint8_t* xq_in, const float* xd_in, int ncols, cudaStream_t st) {
        if (n_mats < 1 || n_mats > 3 || ncols < 1) throw std::invalid_argument("dflash2_poly: bad gemm args");
        const int n_in = mats[0]->n_in;
        const WeightQuant fmt = mats[0]->fmt;
        static const int df2_mma_env = [] {
            const char* v = std::getenv("STRATA_METAL_DF2_MMA");
            if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
            return -1;
        }();
        const bool df2_mma = df2_mma_env >= 0
                                 ? (df2_mma_env != 0)
                                 : (metal_detail::hw_topo().is_apple10 && metal_detail::metal_autotune_enabled());
        int check_rows = 0;
        bool all_mult8 = true;
        for (int i = 0; i < n_mats; ++i) {
            check_rows += mats[i]->n_out;
            if ((mats[i]->n_out & 7) != 0) all_mult8 = false;
        }
        const bool use_ctx_mma =
            (ncols > 8 && fmt == WeightQuant::kQ8_0 && gpu::metal::optimize() && (n_in & 63) == 0);
        const bool can_mma_q4 = df2_mma && fmt == WeightQuant::kQ4_0 && gpu::metal::optimize() &&
                                (n_in & 255) == 0 && check_rows >= 2048 && all_mult8;
        const int max_chunk = can_mma_q4 ? 16 : 8;
        if (ncols > max_chunk && !use_ctx_mma) {
            const int nb = n_in >> 5;
            for (int c0 = 0; c0 < ncols; c0 += max_chunk) {
                const int nc = std::min(max_chunk, ncols - c0);
                float* sub_outs[3];
                for (int i = 0; i < n_mats; ++i) sub_outs[i] = outs[i] + size_t(c0) * size_t(mats[i]->n_out);
                launch_gemm(mats, sub_outs, n_mats,
                            f32_in ? (f32_in + size_t(c0) * size_t(n_in)) : nullptr,
                            xq_in ? (xq_in + size_t(c0) * size_t(n_in)) : nullptr,
                            xd_in ? (xd_in + size_t(c0) * size_t(nb)) : nullptr, nc, st);
            }
            return;
        }

        Df2Args a;
        gpu::metal::Access modes[11]{};
        size_t sizes[11]{};
        int total_rows = 0;
        const int nb = n_in >> 5;
        for (int i = 0; i < n_mats; ++i) {
            const MatSlot& m = *mats[i];
            if (m.n_in != n_in || m.fmt != fmt) throw std::invalid_argument("dflash2_poly: mismatched gemm mats");
            const uint8_t* base = blob + m.off;
            const void* dptr = nullptr;
            size_t q_bytes = 0, d_bytes = 0;
            if (fmt == WeightQuant::kQ8_0) {
                q_bytes = size_t(m.n_out) * size_t(n_in);
                d_bytes = size_t(m.n_out) * size_t(nb) * 2u;
                dptr = base + q_bytes;
            } else if (fmt == WeightQuant::kQ4_0) {
                q_bytes = size_t(m.n_out) * size_t(n_in >> 1);
                d_bytes = size_t(m.n_out) * size_t(nb) * 2u;
                dptr = base + q_bytes;
            } else {
                q_bytes = size_t(m.n_out) * size_t(n_in) * 2u;
            }
            a.p[i * 3 + 0] = base;
            a.p[i * 3 + 1] = dptr;
            a.p[i * 3 + 2] = outs[i];
            modes[i * 3 + 0] = gpu::metal::Access::R;
            modes[i * 3 + 1] = gpu::metal::Access::R;
            modes[i * 3 + 2] = gpu::metal::Access::W;
            sizes[i * 3 + 0] = q_bytes;
            sizes[i * 3 + 1] = d_bytes;
            sizes[i * 3 + 2] = size_t(ncols) * size_t(m.n_out) * 4u;
            a.n[i * 2 + 0] = m.n_out;
            a.n[i * 2 + 1] = total_rows;
            total_rows += m.n_out;
        }
        a.n[6] = n_mats;
        a.n[7] = total_rows;
        a.n[8] = n_in;
        a.n[9] = ncols;
        if (fmt == WeightQuant::kBF16) {
            a.p[9] = f32_in;
            modes[9] = gpu::metal::Access::R;
            sizes[9] = size_t(ncols) * size_t(n_in) * 4u;
        } else {
            a.p[9] = xq_in;
            a.p[10] = xd_in;
            modes[9] = gpu::metal::Access::R;
            modes[10] = gpu::metal::Access::R;
            sizes[9] = size_t(ncols) * size_t(n_in);
            sizes[10] = size_t(ncols) * size_t(nb) * 4u;
        }

        if (use_ctx_mma) {
            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                uint64_t wb = 0;
                for (int i = 0; i < n_mats; ++i) wb += sizes[i * 3 + 0] + sizes[i * 3 + 1];
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::DraftDs, wb,
                                            2ULL * uint64_t(ncols) * uint64_t(total_rows) * uint64_t(n_in)});
            }
            run_df2("df2_gemm_q8_ctx_mma", a, st, {grid_div(total_rows, 32u), grid_div(ncols, 64u), 1}, 128u,
                    {a.p, 11u, true, nullptr, modes, sizes});
            return;
        }

        const char* kname = fmt == WeightQuant::kBF16 ? "df2_gemm_bf16"
                            : (fmt == WeightQuant::kQ4_0 ? "df2_gemm_q4" : "df2_gemm_q8");
        uint32_t rows_per_tg = 4u;
        uint32_t threads = 128u;
        if (can_mma_q4 && ncols >= 4) {
            // Restrict 128-thread NSG=4 Q4 MMA dispatch strictly to total_rows >= 2048 (mma32 for >= 2048,
            // mma64 for >= 8192) so smaller matrices stay on high-occupancy rows_per_tg=4 FP32 df2_gemm_q4.
            const bool use64 = (total_rows >= 8192);
            const bool r16 = (ncols > 8);
            kname = r16 ? (use64 ? "df2_gemm_q4_mma64_r16" : "df2_gemm_q4_mma32_r16")
                        : (use64 ? "df2_gemm_q4_mma64" : "df2_gemm_q4_mma32");
            rows_per_tg = use64 ? 64u : 32u;
        } else if (fmt == WeightQuant::kQ8_0 && gpu::metal::optimize() && (n_in & 31) == 0) {
            if (df2_mma && ncols >= 4 && ncols <= 8 && (n_in & 255) == 0 && total_rows >= 8192 && all_mult8) {
                kname = "df2_gemm_q8_mma64";
                rows_per_tg = 64u;
            }
            if (rows_per_tg == 4u) {
                if (total_rows <= 512 && n_in >= 1024) {
                    kname = "df2_gemm_q8_k4";
                    rows_per_tg = 1u;
                    threads = 128u;
                } else {
                    // 2 warps = 2 rows/TG (1024 TGs for 2048 rows) with 128-bit coalesced uint4 loads,
                    // avoiding df2_gemm_q8_mma32's 165 GB/s strided 32B/row cache-line bottleneck on Apple10.
                    kname = "df2_gemm_q8_2";
                    rows_per_tg = 2u;
                    threads = 64u;
                }
            }
        }
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            uint64_t wb = 0;
            for (int i = 0; i < n_mats; ++i) wb += sizes[i * 3 + 0] + sizes[i * 3 + 1];
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::DraftDs, wb,
                                        2ULL * uint64_t(ncols) * uint64_t(total_rows) * uint64_t(n_in)});
        }
        run_df2(kname, a, st, {grid_div(total_rows, rows_per_tg), 1, 1}, threads,
                {a.p, fmt == WeightQuant::kBF16 ? 10u : 11u, true, nullptr, modes, sizes});
    }

    void launch_attn_part_slot(int layer_idx, int slot, const float* qn_in, const float* kblk_in, const float* v_in,
                               const int32_t* s_dev, const int32_t* ep_dev, float* part_out, cudaStream_t st,
                               int n_spec = 0) {
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = gqa / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;
        const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
        const int causal = cfg.is_causal ? 1 : 0;
        const int B = cfg.block_size;
        const int use_spec = (slot == 0) ? n_spec : 0;

        const size_t kv_ring_b = size_t(kRing) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
        const size_t spec_b = size_t(std::max(1, B - 1)) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
        const size_t part_b = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u * 4u;
        Df2Args a;
        a.p[0] = qn_in;
        a.p[1] = slot_kring(slot, layer_idx);
        a.p[2] = slot_vring(slot, layer_idx);
        a.p[3] = kblk_in;
        a.p[4] = v_in;
        a.p[5] = s_dev;
        a.p[6] = part_out;
        a.p[7] = slot_tag(slot);
        a.p[8] = ep_dev;
        a.p[9] = use_spec > 0 ? spec_k[layer_idx] : nullptr;
        a.p[10] = use_spec > 0 ? spec_v[layer_idx] : nullptr;
        a.n[0] = kRing;
        a.n[1] = win;
        a.n[2] = cfg.num_heads;
        a.n[3] = cfg.num_kv_heads;
        a.n[4] = q_tiles;
        a.n[5] = B;
        a.n[6] = causal;
        a.n[7] = use_spec;
        const gpu::metal::Access modes[11] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sizes[11] = {
            size_t(B) * size_t(cfg.num_heads) * size_t(kHd) * 4u, kv_ring_b, kv_ring_b,
            size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u,
            size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u,
            4u, part_b, size_t(kRing) * 8u, 4u,
            use_spec > 0 ? spec_b : 0u, use_spec > 0 ? spec_b : 0u};
        run_df2("df2_attn_part", a, st, {uint32_t(n_tiles * B), uint32_t(kMaxAttnChunks), 1}, 128,
                {a.p, use_spec > 0 ? 11u : 9u, true, nullptr, modes, sizes});
    }

    void launch_attn_merge_slot(const float* part_in, const int32_t* s_dev, float* ao_out,
                                uint8_t* xq_out, float* xd_out, cudaStream_t st) {
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = gqa / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;
        const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
        const int B = cfg.block_size;
        const int hq = cfg.num_heads * kHd;
        const size_t part_b = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u * 4u;
        const bool bf16 = (wquant == WeightQuant::kBF16);
        Df2Args a;
        a.p[0] = part_in;
        a.p[1] = s_dev;
        a.p[2] = bf16 ? ao_out : nullptr;
        a.p[3] = bf16 ? nullptr : xq_out;
        a.p[4] = bf16 ? nullptr : xd_out;
        a.n[0] = win;
        a.n[1] = cfg.num_heads;
        a.n[2] = cfg.num_kv_heads;
        a.n[3] = q_tiles;
        a.n[4] = B;
        const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[5] = {part_b, 4u, bf16 ? size_t(B) * size_t(hq) * 4u : 0u,
                                 bf16 ? 0u : size_t(B) * size_t(hq),
                                 bf16 ? 0u : size_t(B) * size_t(hq >> 5) * 4u};
        run_df2("df2_attn_merge", a, st, {uint32_t(n_tiles * 32), 1, 1}, kHd,
                {a.p, 5, true, nullptr, modes, sizes});
    }

    void launch_attention(int layer_idx, cudaStream_t st, int slot = 0, int n_spec = 0) {
        launch_attn_part_slot(layer_idx, slot, qn, kblk, v, d_meta + 17, d_meta + 18, part, st, n_spec);
        launch_attn_merge_slot(part, d_meta + 17, ao, xqp, xdp, st);
    }

    bool record_context_kv(int n, const float* h_in, const uint8_t* xq_in, const float* xd_in, const int32_t* pos,
                           const float* rt, float* kc_buf, float* vc_buf, cudaStream_t st, std::string& err,
                           const int32_t* epoch_dev = nullptr, int slot = 0) {
        try {
            const int32_t* ep = epoch_dev ? epoch_dev : (d_meta + 18);
            const size_t kv_ring_b = size_t(kRing) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
            const size_t kv_b = size_t(n) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                const MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                float* os[2] = {kc_buf, vc_buf};
                launch_gemm(ms, os, 2, h_in, xq_in, xd_in, n, st);

                Df2Args a;
                a.p[0] = kc_buf;
                a.p[1] = vc_buf;
                a.p[2] = L.k_norm;
                a.p[3] = pos;
                a.p[4] = rt;
                a.p[5] = slot_kring(slot, l);
                a.p[6] = slot_vring(slot, l);
                a.p[7] = (l == 0) ? slot_tag(slot) : nullptr;
                a.p[8] = ep;
                a.n[0] = kRing;
                a.n[1] = cfg.num_kv_heads;
                a.f[0] = cfg.rms_norm_eps;
                const gpu::metal::Access modes[9] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                    gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
                const size_t sizes[9] = {
                    kv_b, kv_b, size_t(kHd) * 4u, size_t(n) * 4u, size_t(n) * 128u * 4u,
                    kv_ring_b, kv_ring_b, (l == 0) ? size_t(kRing) * 8u : 0u, 4u};
                run_df2("df2_kv_ring", a, st, {uint32_t(n), uint32_t(cfg.num_kv_heads), 1}, kHd,
                        {a.p, 9, true, nullptr, modes, sizes});
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_context_with_meta(const float* taps, int n, const int32_t* meta_dev, cudaStream_t st, std::string& err,
                                  bool do_rope, int slot = 0) {
        try {
            const int tap_n = (int) cfg.tap_layers.size() * cfg.hidden_size;
            const bool bf16 = (wquant == WeightQuant::kBF16);
            if (do_rope) launch_rope_table(meta_dev + 0, n, rt_ctx, st);
            if (!bf16) launch_quant_rows(taps, tap_n, xqc, xdc, n, st);
            const MatSlot* fcm[1] = {&fc_w};
            float* fco[1] = {fcy};
            launch_gemm(fcm, fco, 1, taps, xqc, xdc, n, st);
            launch_rms_quant(fcy, hidden_norm, bf16 ? hctx : nullptr, cfg.hidden_size, cfg.rms_norm_eps,
                             bf16 ? nullptr : xqc, bf16 ? nullptr : xdc, n, st);
            return record_context_kv(n, hctx, xqc, xdc, meta_dev + 0, rt_ctx, kc, vc, st, err, meta_dev + 18, slot);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool record_context(const float* taps, int n, cudaStream_t st, std::string& err, bool do_rope, int slot = 0) {
        return record_context_with_meta(taps, n, d_meta, st, err, do_rope, slot);
    }

    bool record_block(cudaStream_t st, std::string& err, bool do_rope, int slot = 0,
                      bool save_spec_kv = false, int n_spec = 0) {
        try {
            const int B = cfg.block_size;
            const int N = cfg.hidden_size;
            const int I = cfg.intermediate_size;
            const int G = cfg.conv_group_size;
            const int dyn_stride = 2 * cfg.conv_kernel_size * (N / G);
            const int dyn_half = cfg.conv_kernel_size * (N / G);
            const bool bf16 = (wquant == WeightQuant::kBF16);

            if (do_rope) launch_rope_table(d_meta + 8, B, rt_blk, st);

            if (embed_kind == EmbedKind::kDeviceBuf) {
                Df2Args a;
                a.p[0] = tok_embd_dev;
                a.p[1] = d_meta + 24;
                a.p[2] = h;
                a.i64[0] = tok_embd_vocab;
                a.n[0] = (int) tok_embd_type;
                a.n[1] = N;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {0u, size_t(B) * 4u, size_t(B) * size_t(N) * 4u};
                run_df2("df2_embed_gather", a, st, {grid_div(N, 256), uint32_t(B), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else if (embed_kind == EmbedKind::kCallback) {
                embed_fn(d_meta + 24, B, h, st);
            } else if (embed_kind == EmbedKind::kHostFn) {
                Df2Args a;
                a.p[0] = m_anchor_emb;
                a.p[1] = mask_emb_dev;
                a.p[2] = h;
                a.n[0] = N;
                a.n[1] = B;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(N) * 4u, size_t(N) * 4u, size_t(B) * size_t(N) * 4u};
                run_df2("df2_host_embed_fill", a, st, {grid_div(N, 256), 1, 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else {
                err = "dflash2_poly: embedding not bound";
                return false;
            }

            launch_rms_quant(h, layers[0].input_norm, xn, N, cfg.rms_norm_eps,
                             bf16 ? nullptr : xqp, bf16 ? nullptr : xdp, B, st);

            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                {
                    const MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st);
                }
                launch_conv_quant(xn, dyn, dyn_stride, L.attn_conv_base, N, G,
                                  bf16 ? xc : nullptr, bf16 ? nullptr : xqp, bf16 ? nullptr : xdp, B, st);
                {
                    const MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {q, k, v};
                    launch_gemm(m, y, 3, xc, xqp, xdp, B, st);
                }
                {
                    Df2Args a;
                    a.p[0] = q;
                    a.p[1] = k;
                    a.p[2] = L.q_norm;
                    a.p[3] = L.k_norm;
                    a.p[4] = rt_blk;
                    a.p[5] = qn;
                    a.p[6] = kblk;
                    a.n[0] = cfg.num_heads;
                    a.n[1] = cfg.num_kv_heads;
                    a.f[0] = cfg.rms_norm_eps;
                    const size_t qb = size_t(B) * size_t(cfg.num_heads) * size_t(kHd) * 4u;
                    const size_t kb = size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
                    const gpu::metal::Access modes[7] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                        gpu::metal::Access::W};
                    const size_t sizes[7] = {qb, kb, size_t(kHd) * 4u, size_t(kHd) * 4u,
                                             size_t(B) * 128u * 4u, qb, kb};
                    run_df2("df2_norm_rope_qk", a, st,
                            {uint32_t(B), uint32_t(cfg.num_heads + cfg.num_kv_heads), 1}, kHd,
                            {a.p, 7, true, nullptr, modes, sizes});
                }
                if (save_spec_kv && slot == 0 && B > 1 && spec_k[l] && spec_v[l]) {
                    const int cnt = (B - 1) * cfg.num_kv_heads * kHd;
                    Df2Args a;
                    a.p[0] = kblk;
                    a.p[1] = v;
                    a.p[2] = spec_k[l];
                    a.p[3] = spec_v[l];
                    a.n[0] = cnt;
                    const gpu::metal::Access modes[4] = {
                        gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sb = size_t(cnt) * 4u;
                    const size_t sizes[4] = {sb, sb, sb, sb};
                    run_df2("df2_save_spec_kv", a, st, {grid_div(cnt, 256), 1, 1}, 256,
                            {a.p, 4, true, nullptr, modes, sizes});
                }
                launch_attention(l, st, slot, n_spec);
                {
                    const MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {o};
                    launch_gemm(m, y, 1, ao, xqp, xdp, B, st);
                }
                launch_conv_rms_quant(o, dyn + dyn_half, dyn_stride, L.attn_conv_base + 2 * N, h,
                                      L.post_attn_norm, xn, N, G, cfg.rms_norm_eps,
                                      bf16 ? nullptr : xqp, bf16 ? nullptr : xdp, B, st);
                {
                    const MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st);
                }
                launch_conv_quant(xn, dyn, dyn_stride, L.mlp_conv_base, N, G,
                                  bf16 ? xc : nullptr, bf16 ? nullptr : xqp, bf16 ? nullptr : xdp, B, st);
                {
                    const MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                    float* y[2] = {gate, up};
                    launch_gemm(m, y, 2, xc, xqp, xdp, B, st);
                }
                launch_swiglu_quant(gate, up, I, bf16 ? swi : nullptr,
                                    bf16 ? nullptr : xqp, bf16 ? nullptr : xdp, B, st);
                {
                    const MatSlot* m[1] = {&L.down_proj};
                    float* y[1] = {mlp};
                    launch_gemm(m, y, 1, swi, xqp, xdp, B, st);
                }
                const float* next_gamma = (l + 1 < cfg.num_layers) ? layers[(size_t) (l + 1)].input_norm : final_norm;
                float* next_out = (l + 1 < cfg.num_layers) ? xn : fn;
                const bool quant_next = (!bf16) && (l + 1 < cfg.num_layers);
                launch_conv_rms_quant(mlp, dyn + dyn_half, dyn_stride, L.mlp_conv_base + 2 * N, h,
                                      next_gamma, next_out, N, G, cfg.rms_norm_eps,
                                      quant_next ? xqp : nullptr, quant_next ? xdp : nullptr, B, st);
            }

            // ---- LM head + candidate selector over rows 1..ndraft ----
            const float* mask_rows = fn + N;
            if (!bf16) launch_quant_rows(mask_rows, N, xqp, xdp, ndraft, st);
            {
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {hsel};
                launch_gemm(m, y, 1, mask_rows, xqp, xdp, ndraft, st);
            }

            if (head_type == 0u) {
                gemv_f32(static_cast<const float*>(head_w), mask_rows, logits, N, (int) n_dvocab, (int) n_dvocab,
                         ndraft, st);
            } else if (head_type == 30u) {
                gemv_bf16(static_cast<const uint16_t*>(head_w), mask_rows, logits, N, (int) n_dvocab, (int) n_dvocab,
                          ndraft, st);
            } else {
                kernels::native_quantize_q8_1(mask_rows, xq_head, N, ndraft, st);
                if (head_indexed) {
                    const size_t x_row_b = kernels::native_q8_1_bytes(N);
                    for (int r0 = 0; r0 < ndraft; r0 += 8) {
                        const int rc = std::min(8, ndraft - r0);
                        mmvq_rows_indexed((int) head_type, head_w, dvocab,
                                          static_cast<const uint8_t*>(xq_head) + size_t(r0) * x_row_b,
                                          logits + size_t(r0) * size_t(n_dvocab), N, (int) n_dvocab, rc, st);
                    }
                } else {
                    kernels::native_mmvq((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, ndraft, st);
                }
            }
            if (head_scale != 1.0f) axpy(logits, head_scale, logits, (int) (ndraft * n_dvocab), false, st);

            float* cval = reinterpret_cast<float*>(topscratch);
            int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) ndraft * kTopBlocks * kTopK);
            const size_t top_tmp_b = size_t(ndraft) * size_t(kTopBlocks) * size_t(kTopK) * 4u;
            {
                Df2Args a;
                a.p[0] = logits;
                a.p[1] = cval;
                a.p[2] = cidx;
                a.n[0] = (int) n_dvocab;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(ndraft) * size_t(n_dvocab) * 4u, top_tmp_b, top_tmp_b};
                run_df2("df2_topk_part", a, st, {uint32_t(ndraft), uint32_t(kTopBlocks), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            }
            {
                Df2Args a;
                a.p[0] = cval;
                a.p[1] = cidx;
                a.p[2] = dvocab;
                a.p[3] = topval;
                a.p[4] = toptok;
                const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                     gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[5] = {top_tmp_b, top_tmp_b, dvocab ? size_t(n_dvocab) * 4u : 0u,
                                         size_t(ndraft) * size_t(kTopK) * 4u, size_t(ndraft) * size_t(kTopK) * 4u};
                run_df2("df2_topk_merge", a, st, {uint32_t(ndraft), 1, 1}, 256,
                        {a.p, 5, true, nullptr, modes, sizes});
            }
            {
                Df2Args a;
                a.p[0] = hsel;
                a.p[1] = topval;
                a.p[2] = toptok;
                a.p[3] = pred_cb;
                a.p[4] = succ_cb;
                a.p[5] = d_meta + 16;
                a.p[6] = out_tok;
                a.p[7] = out_prob;
                a.i64[0] = cfg.vocab_size;
                a.n[0] = cfg.selector_rank;
                a.n[1] = ndraft;
                a.f[0] = cfg.output_multiplier;
                a.f[1] = cfg.logit_softcap;
                const size_t cb_b = cb_q4 ? size_t(cfg.vocab_size) * size_t(cfg.selector_rank >> 5) * 18u
                                          : size_t(cfg.vocab_size) * size_t(cfg.selector_rank) * 2u;
                if (tree_on && d_tree) {
                    a.p[8] = d_tree;
                    a.n[2] = tree_max_width;
                    a.n[3] = std::clamp(tree_max_nodes - 1, 1, kMaxTreeDrafts);
                    a.f[2] = tree_temp;
                    a.f[3] = tree_decay;
                    const gpu::metal::Access modes[9] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sizes[9] = {
                        size_t(ndraft) * size_t(cfg.selector_rank) * 4u,
                        size_t(ndraft) * size_t(kTopK) * 4u,
                        size_t(ndraft) * size_t(kTopK) * 4u,
                        cb_b, cb_b, 4u, 64u, 64u, sizeof(PolyTreeSpec)};
                    run_df2(cb_q4 ? "df2_select_tree_q4" : "df2_select_tree_bf16", a, st, {1, 1, 1}, 256,
                            {a.p, 9, true, nullptr, modes, sizes});
                } else {
                    const gpu::metal::Access modes[8] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sizes[8] = {
                        size_t(ndraft) * size_t(cfg.selector_rank) * 4u,
                        size_t(ndraft) * size_t(kTopK) * 4u,
                        size_t(ndraft) * size_t(kTopK) * 4u,
                        cb_b, cb_b, 4u, 64u, 64u};
                    run_df2(cb_q4 ? "df2_select_q4" : "df2_select_bf16", a, st, {1, 1, 1}, 256,
                            {a.p, 8, true, nullptr, modes, sizes});
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_round(const float* taps, int n_new, cudaStream_t st, std::string& err, int slot = 0) {
        const bool save_spec = (slot == 0) && chain_on && !tree_on && cfg.block_size >= 2;
        launch_copy_meta(st);
        if (n_new > 0) {
            launch_rope_table(d_meta, 2 * kMaxRows, rt_ctx, st);
            if (!record_context(taps, n_new, st, err, false, slot)) return false;
            return record_block(st, err, false, slot, save_spec, 0);
        } else {
            launch_rope_table(d_meta + 8, cfg.block_size, rt_blk, st);
            return record_block(st, err, false, slot, save_spec, 0);
        }
    }

    bool record_round_chain(cudaStream_t st, std::string& err) {
        launch_copy_meta(st);
        launch_rope_table(d_meta + 8, cfg.block_size, rt_blk, st);
        return record_block(st, err, false, 0, false, cfg.block_size - 1);
    }

    bool capture_chain_graph(std::string& err) {
        if (exec_chain) return true;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture(chain) failed";
            return false;
        }
        const bool ok = record_round_chain(cs, err);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec_chain, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: chain graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec_chain, cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_graph(int n_new, const float* taps, std::string& err) {
        if (exec[n_new]) return true;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture failed";
            return false;
        }
        const bool ok = record_round(taps, n_new, cs, err);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec[n_new], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec[n_new], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_commit_graph(int n, const float* taps, std::string& err) {
        if (n < 1 || n > kLandingRows) return false;
        if (commit_exec[n] && commit_taps == taps) return true;
        if (commit_taps != taps) {
            for (auto& e : commit_exec) {
                if (e) {
                    cudaGraphExecDestroy(e);
                    e = nullptr;
                }
            }
            commit_taps = taps;
        }
        if (cudaStreamBeginCapture(commit_cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: commit cudaStreamBeginCapture failed";
            return false;
        }
        launch_copy_cmeta(commit_cs);
        const bool ok = record_context_with_meta(taps, n, d_cmeta, commit_cs, err, true);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(commit_cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&commit_exec[n], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: commit graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(commit_exec[n], commit_cs);
        cudaStreamSynchronize(commit_cs);
        return true;
    }

    bool capture_fused_graph(int t, const float* taps, std::string& err) {
        if (t < 1 || t > kMaxRows) return false;
        if (fused_exec[t] && fused_taps == taps) return true;
        if (fused_taps != taps) {
            for (auto& e : fused_exec) {
                if (e) {
                    cudaGraphExecDestroy(e);
                    e = nullptr;
                }
            }
            fused_taps = taps;
        }
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: fused cudaStreamBeginCapture failed";
            return false;
        }
        launch_rope_table(d_meta, 2 * kMaxRows, rt_ctx, cs);
        const bool save_spec = chain_on && !tree_on && cfg.block_size >= 2;
        const bool ok = record_context_with_meta(taps, t, d_meta, cs, err, false) &&
                        record_block(cs, err, false, 0, save_spec, 0);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&fused_exec[t], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: fused graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(fused_exec[t], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool ensure_fused_tree_scratch(std::string& err) {
        if (d_cpath && taps_compact) return true;
        const size_t tap_n = std::max<size_t>(cfg.tap_layers.size(), 1) * (size_t) cfg.hidden_size;
        if (!d_cpath) {
            const size_t cpath_bytes = size_t(kMaxRows) * sizeof(int32_t);
            if (cudaMalloc((void**) &d_cpath, cpath_bytes) != cudaSuccess) {
                err = "dflash2_poly: alloc d_cpath failed";
                return false;
            }
            vram += cpath_bytes;
        }
        if (!taps_compact) {
            const size_t compact_bytes = size_t(kMaxRows) * tap_n * sizeof(float);
            if (cudaMalloc((void**) &taps_compact, compact_bytes) != cudaSuccess) {
                err = "dflash2_poly: alloc taps_compact failed";
                return false;
            }
            vram += compact_bytes;
        }
        return true;
    }

    void launch_gather_taps_path(const float* taps_dev, int t_rows, cudaStream_t st) {
        const int tap_n = (int) cfg.tap_layers.size() * cfg.hidden_size;
        Df2Args a;
        a.p[0] = taps_dev;
        a.p[1] = d_cpath;
        a.p[2] = d_acc;
        a.p[3] = taps_compact;
        a.n[0] = tap_n;
        a.n[1] = t_rows;
        const gpu::metal::Access modes[4] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
        };
        const size_t sizes[4] = {
            size_t(t_rows) * size_t(tap_n) * sizeof(float),
            size_t(kMaxRows) * sizeof(int32_t),
            2u * sizeof(int32_t),
            size_t(kMaxRows) * size_t(tap_n) * sizeof(float),
        };
        run_df2("df2_gather_taps_path", a, st, {grid_div(tap_n, 256), uint32_t(kMaxRows), 1}, 256,
                {a.p, 4, true, nullptr, modes, sizes});
    }

    bool capture_fused_tree_graph(std::string& err) {
        if (fused_tree_exec) return true;
        if (!taps_compact) return false;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: fused tree cudaStreamBeginCapture failed";
            return false;
        }
        launch_rope_table(d_meta, 2 * kMaxRows, rt_ctx, cs);
        const bool save_spec = chain_on && !tree_on && cfg.block_size >= 2;
        const bool ok = record_context_with_meta(taps_compact, kMaxRows, d_meta, cs, err, false) &&
                        record_block(cs, err, false, 0, save_spec, 0);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&fused_tree_exec, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: fused tree graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(fused_tree_exec, cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool ensure_ctx_batch() {
        if (ctx_batch) return true;
        auto* cb = new CtxBatch();
        constexpr int B = CtxBatch::kB;
        const size_t N = (size_t) cfg.hidden_size;
        const size_t tap_n = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        auto dev = [&](auto** p, size_t cnt) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            return cudaMalloc((void**) p, cnt * sizeof(T)) == cudaSuccess;
        };
        const bool ok = dev(&cb->pos, B) && dev(&cb->rt, (size_t) B * 128) &&
                        dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64) &&
                        dev(&cb->fcy, (size_t) B * N) && dev(&cb->hctx, (size_t) B * N) &&
                        dev(&cb->kc, (size_t) B * cfg.num_kv_heads * kHd) &&
                        dev(&cb->vc, (size_t) B * cfg.num_kv_heads * kHd);
        if (!ok) {
            ctx_batch = cb;
            free_ctx_batch();
            return false;
        }
        ctx_batch = cb;
        return true;
    }
};

// ============================================================================
// Public DFlash2Drafter implementation
// ============================================================================

DFlash2Drafter::DFlash2Drafter() : impl_(new Impl()) {}
DFlash2Drafter::~DFlash2Drafter() { delete impl_; }

bool DFlash2Drafter::validate_taps(int target_n_layer, std::string& err) const {
    if (!impl_ || impl_->cfg.tap_layers.empty()) {
        err = "dflash2_poly: tap_layers is empty";
        return false;
    }
    for (size_t i = 0; i < impl_->cfg.tap_layers.size(); ++i) {
        const int t = impl_->cfg.tap_layers[i];
        if (t < 0 || (target_n_layer > 0 && t >= target_n_layer)) {
            err = "dflash2_poly: tap layer " + std::to_string(t) + " out of range [0, " +
                  std::to_string(target_n_layer) + ")";
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (impl_->cfg.tap_layers[j] == t) {
                err = "dflash2_poly: duplicate tap layer " + std::to_string(t);
                return false;
            }
        }
    }
    return true;
}

bool DFlash2Drafter::load(const std::string& path, int device, std::string& err, const LoadOptions& opts) {
    impl_->release_all();
    namespace fs = std::filesystem;
    std::string cfg_path, st_path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        cfg_path = (fs::path(path) / "config.json").string();
        st_path = (fs::path(path) / "model.safetensors").string();
    } else {
        st_path = path;
        cfg_path = (fs::path(path).parent_path() / "config.json").string();
    }

    std::string cfg_text;
    {
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) {
            err = "dflash2_poly: cannot open " + cfg_path;
            return false;
        }
        cfg_text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    JsonVal jcfg;
    std::string jerr;
    if (!JsonParser(cfg_text).parse(jcfg, jerr) || jcfg.type != JsonVal::kObj) {
        err = "dflash2_poly: malformed " + cfg_path + " (" + jerr + ")";
        return false;
    }

    Config& C = impl_->cfg;
    C = Config{};
    auto get_i = [&](const JsonVal& obj, const char* k, int def) -> int {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (int) v->i64 : def;
    };
    auto get_i64 = [&](const JsonVal& obj, const char* k, int64_t def) -> int64_t {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? v->i64 : def;
    };
    auto get_f = [&](const JsonVal& obj, const char* k, float def) -> float {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (float) v->num : def;
    };
    auto get_b = [&](const JsonVal& obj, const char* k, bool def) -> bool {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kBool) ? v->b : def;
    };

    C.hidden_size = get_i(jcfg, "hidden_size", 0);
    C.num_layers = get_i(jcfg, "num_hidden_layers", 0);
    C.num_heads = get_i(jcfg, "num_attention_heads", 0);
    C.num_kv_heads = get_i(jcfg, "num_key_value_heads", 0);
    C.head_dim = get_i(jcfg, "head_dim", 128);
    C.intermediate_size = get_i(jcfg, "intermediate_size", 0);
    C.vocab_size = get_i64(jcfg, "draft_vocab_size", get_i64(jcfg, "vocab_size", 0));
    C.block_size = get_i(jcfg, "block_size", 8);
    C.sliding_window = get_i(jcfg, "sliding_window", 2048);
    C.use_sliding_window = get_b(jcfg, "use_sliding_window", true);
    C.is_causal = get_b(jcfg, "is_causal", false);
    C.use_gemma_norm = get_b(jcfg, "use_gemma_norm", false);
    C.rms_norm_eps = get_f(jcfg, "rms_norm_eps", 1e-6f);
    C.rope_theta = get_f(jcfg, "rope_theta", 10000.0f);
    if (const JsonVal* rs = jcfg.get("rope_scaling")) C.rope_theta = get_f(*rs, "rope_theta", C.rope_theta);
    if (const JsonVal* rp = jcfg.get("rope_parameters")) C.rope_theta = get_f(*rp, "rope_theta", C.rope_theta);

    const JsonVal* dc = jcfg.get("dflash_config");
    if (!dc || dc->type != JsonVal::kObj) {
        err = "dflash2_poly: config.json missing dflash_config object";
        return false;
    }
    C.block_size = get_i(*dc, "block_size", C.block_size);
    C.mask_token_id = get_i(*dc, "mask_token_id", -1);
    C.conv_kernel_size = get_i(*dc, "conv_kernel_size", 2);
    C.conv_group_size = get_i(*dc, "conv_group_size", 16);
    C.selector_rank = get_i(*dc, "selector_rank", 256);
    C.selector_top_k = get_i(*dc, "selector_top_k", 16);
    C.output_multiplier = get_f(*dc, "output_multiplier", 1.0f);
    C.logit_softcap = get_f(*dc, "final_logit_softcapping", 0.0f);
    if (const JsonVal* tl = dc->get("target_layer_ids"); tl && tl->type == JsonVal::kArr) {
        for (const auto& x : tl->arr) {
            if (x.type != JsonVal::kNum) {
                err = "dflash2_poly: non-numeric entry in target_layer_ids";
                return false;
            }
            C.tap_layers.push_back((int) x.i64);
        }
    }

    if (!validate_taps(opts.target_n_layer, err)) return false;
    if (opts.target_n_embd > 0 && C.hidden_size != opts.target_n_embd) {
        err = "dflash2_poly: hidden_size " + std::to_string(C.hidden_size) + " != target n_embd " +
              std::to_string(opts.target_n_embd);
        return false;
    }
    if (opts.target_n_vocab > 0 && C.vocab_size > opts.target_n_vocab) {
        err = "dflash2_poly: draft vocab " + std::to_string(C.vocab_size) + " > target n_vocab " +
              std::to_string(opts.target_n_vocab);
        return false;
    }
    if (C.hidden_size <= 0 || C.hidden_size % 512 != 0 || C.hidden_size > 3072 ||
        C.intermediate_size <= 0 || C.intermediate_size % 512 != 0 ||
        C.num_layers < 1 || C.num_layers > 8 || C.head_dim != kHd ||
        C.num_kv_heads < 1 || C.num_kv_heads > 16 || C.num_heads < C.num_kv_heads ||
        C.num_heads % C.num_kv_heads != 0 || ((C.num_heads / C.num_kv_heads) % 4) != 0 ||
        C.block_size < 2 || C.block_size > kMaxRows || C.conv_kernel_size != 2 ||
        C.conv_group_size <= 0 || C.hidden_size % C.conv_group_size != 0 ||
        ((2 * C.conv_kernel_size * (C.hidden_size / C.conv_group_size)) % 16) != 0 ||
        C.selector_rank != 256 || C.selector_top_k != kTopK ||
        (C.use_sliding_window && (C.sliding_window < C.block_size || C.sliding_window + 16 > kRing)) ||
        C.vocab_size <= 0 || C.mask_token_id < 0 || C.mask_token_id >= C.vocab_size) {
        err = "dflash2_poly: unsupported drafter geometry in " + cfg_path;
        return false;
    }

    WeightQuant wq = opts.quant;
    if (wq == WeightQuant::kAuto) {
        wq = WeightQuant::kQ8_0;
        if (const char* e = std::getenv("STRATA_POLY_DF2_QUANT"); e && *e) {
            if (std::strcmp(e, "bf16") == 0 || std::strcmp(e, "BF16") == 0) wq = WeightQuant::kBF16;
            else if (std::strcmp(e, "q8_0") == 0 || std::strcmp(e, "Q8_0") == 0 || std::strcmp(e, "q8") == 0)
                wq = WeightQuant::kQ8_0;
            else if (std::strcmp(e, "q4_0") == 0 || std::strcmp(e, "Q4_0") == 0 || std::strcmp(e, "q4") == 0)
                wq = WeightQuant::kQ4_0;
        }
    }
    impl_->wquant = wq;
    impl_->cb_q4 = opts.codebook_q4;
    if (const char* e = std::getenv("STRATA_POLY_DF2_CB_Q4"); e && *e) impl_->cb_q4 = (e[0] == '1');

    SafeTensorsFile st;
    if (!st.open(st_path, err)) return false;

    const int N = C.hidden_size;
    const int I = C.intermediate_size;
    const int HQ = C.num_heads * kHd;
    const int KV = C.num_kv_heads * kHd;
    const int TAP_N = (int) C.tap_layers.size() * N;
    const int DYN_R = 2 * C.conv_kernel_size * (N / C.conv_group_size);
    const int R = C.selector_rank;

    struct PlanItem {
        std::string name;
        enum Kind { kMat, kNormF32, kBaseF32, kCodebook } kind;
        int64_t rows = 0, cols = 0;
        size_t dst_off = 0, dst_bytes = 0;
        bool gemma_add1 = false;
    };
    std::vector<PlanItem> plan;
    size_t blob_bytes = 0;
    size_t max_src_bytes = 0;

    auto add_item = [&](const std::string& name, PlanItem::Kind kind, int64_t rows, int64_t cols,
                        bool gemma_add1 = false) -> bool {
        const SafeTensorsFile::Entry* e = st.find(name);
        if (!e) {
            err = "dflash2_poly: missing tensor '" + name + "' in " + st_path;
            return false;
        }
        if (e->dtype != "BF16" && e->dtype != "F32") {
            err = "dflash2_poly: tensor '" + name + "' has unsupported dtype " + e->dtype;
            return false;
        }
        if (e->elements() != rows * cols) {
            err = "dflash2_poly: tensor '" + name + "' element count mismatch (got " + std::to_string(e->elements()) +
                  ", expected " + std::to_string(rows * cols) + ")";
            return false;
        }
        const size_t src_b = (size_t) (e->end - e->begin);
        max_src_bytes = std::max(max_src_bytes, src_b);

        size_t dst_b = 0;
        if (kind == PlanItem::kMat) {
            if (wq == WeightQuant::kBF16) dst_b = (size_t) rows * (size_t) cols * 2u;
            else if (wq == WeightQuant::kQ8_0) dst_b = (size_t) rows * (size_t) (cols / 32) * 34u;
            else dst_b = (size_t) rows * (size_t) (cols / 32) * 18u;
        } else if (kind == PlanItem::kNormF32 || kind == PlanItem::kBaseF32) {
            dst_b = (size_t) rows * (size_t) cols * 4u;
        } else {
            dst_b = impl_->cb_q4 ? ((size_t) rows * (size_t) (cols / 32) * 18u) : ((size_t) rows * (size_t) cols * 2u);
        }
        blob_bytes = align256(blob_bytes);
        plan.push_back(PlanItem{name, kind, rows, cols, blob_bytes, dst_b, gemma_add1});
        blob_bytes += dst_b;
        return true;
    };

    const bool gn = C.use_gemma_norm;
    if (!add_item("fc.weight", PlanItem::kMat, N, TAP_N)) return false;
    if (!add_item("hidden_norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("candidate_selector.hidden_projection.weight", PlanItem::kMat, R, N)) return false;
    if (!add_item("candidate_selector.predecessor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;
    if (!add_item("candidate_selector.successor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;

    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        if (!add_item(p + "input_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "post_attention_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "self_attn.q_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "self_attn.k_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "attention_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "mlp_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "attention_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "mlp_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "self_attn.q_proj.weight", PlanItem::kMat, HQ, N)) return false;
        if (!add_item(p + "self_attn.k_proj.weight", PlanItem::kMat, KV, N)) return false;
        if (!add_item(p + "self_attn.v_proj.weight", PlanItem::kMat, KV, N)) return false;
        if (!add_item(p + "self_attn.o_proj.weight", PlanItem::kMat, N, HQ)) return false;
        if (!add_item(p + "mlp.gate_proj.weight", PlanItem::kMat, I, N)) return false;
        if (!add_item(p + "mlp.up_proj.weight", PlanItem::kMat, I, N)) return false;
        if (!add_item(p + "mlp.down_proj.weight", PlanItem::kMat, N, I)) return false;
    }
    blob_bytes = align256(blob_bytes);

    impl_->device = device;
    if (cudaStreamCreate(&impl_->cs) != cudaSuccess || cudaStreamCreate(&impl_->commit_cs) != cudaSuccess ||
        cudaEventCreateWithFlags(&impl_->ev_commit_done, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2_poly: failed creating Metal streams/events";
        impl_->release_all();
        return false;
    }
    if (const char* e = std::getenv("STRATA_POLY_DF2_TIMING"); e && e[0] == '1') {
        impl_->timing = true;
        cudaEventCreate(&impl_->ev_a);
        cudaEventCreate(&impl_->ev_b);
    }

    if (cudaMalloc((void**) &impl_->blob, blob_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating " + std::to_string(blob_bytes >> 20) + " MiB weight arena";
        impl_->release_all();
        return false;
    }
    impl_->vram += blob_bytes;

    uint8_t* tmp_dev = nullptr;
    if (cudaMalloc((void**) &tmp_dev, max_src_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating upload staging buffer";
        impl_->release_all();
        return false;
    }
    struct TmpGuard {
        uint8_t* p;
        ~TmpGuard() { if (p) cudaFree(p); }
    } tmp_guard{tmp_dev};

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) {
        err = "dflash2_poly: cannot reopen " + st_path;
        impl_->release_all();
        return false;
    }
    std::vector<uint8_t> hbuf;
    std::unordered_map<std::string, size_t> slot_off;
    try {
        for (const PlanItem& item : plan) {
            const SafeTensorsFile::Entry* e = st.find(item.name);
            if (!st.read_into(sf, *e, hbuf, err)) {
                impl_->release_all();
                return false;
            }
            const int64_t nel = item.rows * item.cols;
            uint8_t* dst = impl_->blob + item.dst_off;
            slot_off[item.name] = item.dst_off;

            if (item.kind == PlanItem::kNormF32 || item.kind == PlanItem::kBaseF32) {
                if (e->dtype == "F32") {
                    if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    if (item.gemma_add1) {
                        Df2Args a;
                        a.p[0] = dst;
                        a.i64[0] = nel;
                        a.f[0] = 1.0f;
                        const gpu::metal::Access m[1] = {gpu::metal::Access::RW};
                        const size_t sz[1] = {size_t(nel) * 4u};
                        run_df2("df2_add_const_f32", a, impl_->cs, {grid_div(nel, 256), 1, 1}, 256,
                                {a.p, 1, true, nullptr, m, sz});
                    }
                } else {
                    if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    Df2Args a;
                    a.p[0] = tmp_dev;
                    a.p[1] = dst;
                    a.i64[0] = nel;
                    a.f[0] = item.gemma_add1 ? 1.0f : 0.0f;
                    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                    const size_t sz[2] = {hbuf.size(), size_t(nel) * 4u};
                    run_df2("df2_bf16_to_f32", a, impl_->cs, {grid_div(nel, 256), 1, 1}, 256,
                            {a.p, 2, true, nullptr, m, sz});
                    cudaStreamSynchronize(impl_->cs);
                }
            } else if (item.kind == PlanItem::kCodebook) {
                if (e->dtype != "BF16") {
                    err = "dflash2_poly: codebook '" + item.name + "' must be BF16";
                    impl_->release_all();
                    return false;
                }
                if (!impl_->cb_q4) {
                    if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                } else {
                    if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    const int64_t nblk = nel / 32;
                    Df2Args a;
                    a.p[0] = tmp_dev;
                    a.p[1] = dst;
                    a.i64[0] = nblk;
                    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                    const size_t sz[2] = {hbuf.size(), size_t(nblk) * 18u};
                    run_df2("df2_bf16_to_q4_cb", a, impl_->cs, {grid_div(nblk, 256), 1, 1}, 256,
                            {a.p, 2, true, nullptr, m, sz});
                    cudaStreamSynchronize(impl_->cs);
                }
            } else {
                if (e->dtype != "BF16") {
                    err = "dflash2_poly: matrix '" + item.name + "' must be BF16";
                    impl_->release_all();
                    return false;
                }
                if (wq == WeightQuant::kBF16) {
                    if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                } else {
                    if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    const int64_t nblk = nel / 32;
                    Df2Args a;
                    a.p[0] = tmp_dev;
                    a.p[1] = dst;
                    const size_t q_bytes = (wq == WeightQuant::kQ8_0) ? size_t(nel) : size_t(nel / 2);
                    a.p[2] = dst + q_bytes;
                    a.i64[0] = nblk;
                    const gpu::metal::Access m[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sz[3] = {hbuf.size(), q_bytes, size_t(nblk) * 2u};
                    run_df2(wq == WeightQuant::kQ8_0 ? "df2_bf16_to_q8_row" : "df2_bf16_to_q4_row",
                            a, impl_->cs, {grid_div(nblk, 256), 1, 1}, 256, {a.p, 3, true, nullptr, m, sz});
                    cudaStreamSynchronize(impl_->cs);
                }
            }
        }
        cudaStreamSynchronize(impl_->cs);
    } catch (const std::exception& ex) {
        err = std::string("dflash2_poly: Metal conversion failed: ") + ex.what();
        impl_->release_all();
        return false;
    }

    auto mat_slot = [&](const std::string& name, int rows, int cols) {
        return Impl::MatSlot{slot_off.at(name), rows, cols, wq};
    };
    auto f32_ptr = [&](const std::string& name) -> const float* {
        return reinterpret_cast<const float*>(impl_->blob + slot_off.at(name));
    };

    impl_->fc_w = mat_slot("fc.weight", N, TAP_N);
    impl_->sel_proj_w = mat_slot("candidate_selector.hidden_projection.weight", R, N);
    impl_->hidden_norm = f32_ptr("hidden_norm.weight");
    impl_->final_norm = f32_ptr("norm.weight");
    impl_->pred_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.predecessor_codebook"));
    impl_->succ_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.successor_codebook"));

    impl_->layers.resize((size_t) C.num_layers);
    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Impl::LayerWeights& L = impl_->layers[(size_t) l];
        L.input_norm = f32_ptr(p + "input_layernorm.weight");
        L.post_attn_norm = f32_ptr(p + "post_attention_layernorm.weight");
        L.q_norm = f32_ptr(p + "self_attn.q_norm.weight");
        L.k_norm = f32_ptr(p + "self_attn.k_norm.weight");
        L.attn_conv_base = f32_ptr(p + "attention_conv.base_kernel");
        L.mlp_conv_base = f32_ptr(p + "mlp_conv.base_kernel");
        L.attn_conv_proj = mat_slot(p + "attention_conv.kernel_projection.weight", DYN_R, N);
        L.mlp_conv_proj = mat_slot(p + "mlp_conv.kernel_projection.weight", DYN_R, N);
        L.q_proj = mat_slot(p + "self_attn.q_proj.weight", HQ, N);
        L.k_proj = mat_slot(p + "self_attn.k_proj.weight", KV, N);
        L.v_proj = mat_slot(p + "self_attn.v_proj.weight", KV, N);
        L.o_proj = mat_slot(p + "self_attn.o_proj.weight", N, HQ);
        L.gate_proj = mat_slot(p + "mlp.gate_proj.weight", I, N);
        L.up_proj = mat_slot(p + "mlp.up_proj.weight", I, N);
        L.down_proj = mat_slot(p + "mlp.down_proj.weight", N, I);
    }

    auto dev_alloc = [&](auto** p, size_t cnt) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, cnt * sizeof(T)) != cudaSuccess) return false;
        impl_->vram += cnt * sizeof(T);
        return true;
    };
    const size_t B = kMaxRows;
    const size_t CL = kLandingRows;
    const size_t max_k_act = std::max<size_t>({(size_t) TAP_N, (size_t) I, (size_t) HQ, (size_t) N});
    const int n_tiles = C.num_kv_heads * ((C.num_heads / C.num_kv_heads) / 4);

    bool ok = dev_alloc(&impl_->d_meta, 32) &&
              dev_alloc(&impl_->d_cmeta, 32) &&
              dev_alloc(&impl_->xq_head, kernels::native_q8_1_bytes(N, kMaxRows) + 4096) &&
              dev_alloc(&impl_->xqp, B * max_k_act + 4096) &&
              dev_alloc(&impl_->xdp, B * (max_k_act / 32) + 64) &&
              dev_alloc(&impl_->xqc, CL * (size_t) TAP_N + 4096) &&
              dev_alloc(&impl_->xdc, CL * ((size_t) TAP_N / 32) + 64) &&
              dev_alloc(&impl_->rt_ctx, 2 * CL * 128) &&
              dev_alloc(&impl_->rope_inv_hi, 64) &&
              dev_alloc(&impl_->rope_inv_lo, 64) &&
              dev_alloc(&impl_->fcy, CL * N) &&
              dev_alloc(&impl_->hctx, CL * N) &&
              dev_alloc(&impl_->kc, CL * KV) &&
              dev_alloc(&impl_->vc, CL * KV) &&
              dev_alloc(&impl_->h, B * N) &&
              dev_alloc(&impl_->xn, B * N) &&
              dev_alloc(&impl_->xc, B * N) &&
              dev_alloc(&impl_->dyn, B * DYN_R) &&
              dev_alloc(&impl_->q, B * HQ) &&
              dev_alloc(&impl_->qn, B * HQ) &&
              dev_alloc(&impl_->k, B * KV) &&
              dev_alloc(&impl_->v, B * KV) &&
              dev_alloc(&impl_->kblk, B * KV) &&
              dev_alloc(&impl_->ao, B * HQ) &&
              dev_alloc(&impl_->o, B * N) &&
              dev_alloc(&impl_->gate, B * I) &&
              dev_alloc(&impl_->up, B * I) &&
              dev_alloc(&impl_->swi, B * I) &&
              dev_alloc(&impl_->mlp, B * N) &&
              dev_alloc(&impl_->part, (size_t) kMaxAttnChunks * (size_t) n_tiles * 32 * 130) &&
              dev_alloc(&impl_->fn, B * N) &&
              dev_alloc(&impl_->topval, (size_t) kMaxDrafts * kTopK) &&
              dev_alloc(&impl_->toptok, (size_t) kMaxDrafts * kTopK) &&
              dev_alloc(&impl_->hsel, (size_t) kMaxDrafts * R) &&
              dev_alloc(&impl_->topscratch, (size_t) kMaxDrafts * kTopBlocks * kTopK * 2) &&
              dev_alloc(&impl_->landing, CL * (size_t) TAP_N) &&
              dev_alloc(&impl_->tag, (size_t) kRing);
    {
        const char* ce = std::getenv("STRATA_POLY_DF2_CHAIN");
        impl_->chain_on = !(ce && ce[0] == '0') && C.block_size >= 2;
    }
    const size_t spec_elems = (size_t) std::max(1, C.block_size - 1) * (size_t) C.num_kv_heads * (size_t) kHd;
    for (int l = 0; ok && l < C.num_layers; ++l) {
        ok = dev_alloc(&impl_->kring[l], (size_t) kRing * C.num_kv_heads * kHd) &&
             dev_alloc(&impl_->vring[l], (size_t) kRing * C.num_kv_heads * kHd);
        if (ok && impl_->chain_on) {
            ok = dev_alloc(&impl_->spec_k[l], spec_elems) && dev_alloc(&impl_->spec_v[l], spec_elems);
        }
    }
    if (!ok) {
        err = "dflash2_poly: failed allocating scratch/ring buffers on Metal";
        impl_->release_all();
        return false;
    }

    void *hd = nullptr, *dd = nullptr;
    if (!alloc_mapped(32 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_meta = static_cast<int32_t*>(hd);
    impl_->m_meta = static_cast<int32_t*>(dd);
    if (!alloc_mapped(32 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped commit meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_cmeta = static_cast<int32_t*>(hd);
    impl_->m_cmeta = static_cast<int32_t*>(dd);
    if (!alloc_mapped(64 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped output allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_out = static_cast<int32_t*>(hd);
    impl_->out_tok = static_cast<int32_t*>(dd);
    impl_->out_prob = reinterpret_cast<float*>(dd) + 16;
    if (!alloc_mapped(4 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped accept allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_acc = static_cast<int32_t*>(hd);
    impl_->d_acc = static_cast<int32_t*>(dd);
    if (!alloc_mapped(sizeof(PolyTreeSpec), &hd, &dd)) {
        err = "dflash2_poly: mapped tree allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_tree = static_cast<PolyTreeSpec*>(hd);
    impl_->d_tree = static_cast<PolyTreeSpec*>(dd);
    fill_linear_poly_tree(*impl_->h_tree, C.block_size);

    impl_->rt_blk = impl_->rt_ctx + B * 128;
    impl_->ndraft = C.block_size - 1;

    cudaMemset(impl_->rt_ctx, 0, 2 * CL * 128 * sizeof(float));
    cudaMemset(impl_->tag, 0xff, (size_t) kRing * sizeof(int64_t));
    cudaMemset(impl_->xqp, 0, B * max_k_act + 4096);
    cudaMemset(impl_->xdp, 0, (B * (max_k_act / 32) + 64) * sizeof(float));
    cudaMemset(impl_->xqc, 0, CL * (size_t) TAP_N + 4096);
    cudaMemset(impl_->xdc, 0, (CL * ((size_t) TAP_N / 32) + 64) * sizeof(float));
    cudaMemset(impl_->landing, 0, CL * (size_t) TAP_N * sizeof(float));
    for (int l = 0; l < C.num_layers; ++l) {
        cudaMemset(impl_->kring[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(float));
        cudaMemset(impl_->vring[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(float));
        if (impl_->spec_k[l]) cudaMemset(impl_->spec_k[l], 0, spec_elems * sizeof(float));
        if (impl_->spec_v[l]) cudaMemset(impl_->spec_v[l], 0, spec_elems * sizeof(float));
    }

    float inv_hi[64], inv_lo[64];
    for (int i = 0; i < 64; ++i) {
        const double inv = std::pow((double) C.rope_theta, -(double) (2 * i) / (double) kHd);
        inv_hi[i] = (float) inv;
        inv_lo[i] = (float) (inv - (double) inv_hi[i]);
    }
    cudaMemcpy(impl_->rope_inv_hi, inv_hi, sizeof(inv_hi), cudaMemcpyHostToDevice);
    cudaMemcpy(impl_->rope_inv_lo, inv_lo, sizeof(inv_lo), cudaMemcpyHostToDevice);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: init sync failed";
        impl_->release_all();
        return false;
    }

    impl_->loaded = true;
    return true;
}

bool DFlash2Drafter::bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_device_embed()";
        return false;
    }
    if (!tok_embd_dev || n_vocab < impl_->cfg.vocab_size) {
        err = "dflash2_poly: invalid device token_embd pointer or vocab size";
        return false;
    }
    switch (tok_type) {
    case 0u: case 1u: case 2u: case 6u: case 8u:
    case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
        break;
    default:
        err = "dflash2_poly: unsupported device token_embd GGUF type " + std::to_string(tok_type);
        return false;
    }
    impl_->sync_all_streams();
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kDeviceBuf;
    impl_->tok_embd_dev = tok_embd_dev;
    impl_->tok_embd_type = tok_type;
    impl_->tok_embd_vocab = n_vocab;
    impl_->embed_fn = nullptr;
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_embed_fn(EmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_embed_fn()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty EmbedFn";
        return false;
    }
    impl_->sync_all_streams();
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kCallback;
    impl_->embed_fn = std::move(fn);
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_host_embed(HostEmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_host_embed()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty HostEmbedFn";
        return false;
    }
    impl_->sync_all_streams();
    impl_->drop_graphs();
    const size_t N = (size_t) impl_->cfg.hidden_size;
    if (!impl_->mask_emb_dev) {
        if (cudaMalloc((void**) &impl_->mask_emb_dev, N * sizeof(float)) != cudaSuccess) {
            err = "dflash2_poly: failed allocating mask embedding buffer";
            return false;
        }
        impl_->vram += N * sizeof(float);
    }
    if (!impl_->h_anchor_emb) {
        void *hd = nullptr, *dd = nullptr;
        if (!alloc_mapped(N * sizeof(float), &hd, &dd)) {
            err = "dflash2_poly: failed allocating mapped anchor embedding buffer";
            return false;
        }
        impl_->h_anchor_emb = static_cast<float*>(hd);
        impl_->m_anchor_emb = static_cast<float*>(dd);
    }
    std::vector<float> mask_row(N);
    fn(impl_->cfg.mask_token_id, mask_row.data());
    if (cudaMemcpy(impl_->mask_emb_dev, mask_row.data(), N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2_poly: failed uploading mask token embedding";
        return false;
    }
    impl_->embed_kind = Impl::EmbedKind::kHostFn;
    impl_->host_embed_fn = std::move(fn);
    impl_->embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                               const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_head()";
        return false;
    }
    if (!head_w_dev || head_rows <= 0) {
        err = "dflash2_poly: invalid head_w_dev or head_rows";
        return false;
    }
    if (head_type != 0u && head_type != 30u && !kernels::native_mmvq_supported((int) head_type)) {
        err = "dflash2_poly: unsupported head GGUF type " + std::to_string(head_type);
        return false;
    }

    impl_->sync_all_streams();
    impl_->drop_graphs();
    impl_->free_batch_work();
    impl_->bound_head = false;
    impl_->head_w = nullptr;
    impl_->head_indexed = false;
    impl_->n_dvocab = 0;
    if (impl_->dvocab) {
        cudaFree(impl_->dvocab);
        impl_->dvocab = nullptr;
        impl_->vram -= impl_->dvocab_bytes;
        impl_->dvocab_bytes = 0;
    }
    if (impl_->dhead) {
        cudaFree(impl_->dhead);
        impl_->dhead = nullptr;
        impl_->vram -= impl_->dhead_bytes;
        impl_->dhead_bytes = 0;
    }
    if (impl_->logits) {
        cudaFree(impl_->logits);
        impl_->logits = nullptr;
        impl_->vram -= impl_->logits_bytes;
        impl_->logits_bytes = 0;
    }

    const int N = impl_->cfg.hidden_size;
    const void* active_head = head_w_dev;
    int64_t active_rows = head_rows;

    if (!draft_vocab.empty()) {
        for (int32_t id : draft_vocab) {
            if (id < 0 || id >= head_rows) {
                err = "dflash2_poly: draft_vocab id out of range";
                return false;
            }
        }
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        if (cudaMalloc((void**) &impl_->dvocab, dv_bytes) != cudaSuccess) {
            err = "dflash2_poly: failed allocating draft_vocab index buffer";
            return false;
        }
        cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice);
        impl_->vram += dv_bytes;
        impl_->dvocab_bytes = dv_bytes;
        active_rows = (int64_t) draft_vocab.size();
        if (head_type != 0u && head_type != 30u) {
            // In-place zero-copy indexed head via mmvq_rows_indexed() (saves 170-415 MiB vs gathering dhead).
            active_head = head_w_dev;
            impl_->head_indexed = true;
        } else {
            const size_t row_bytes = (head_type == 0u) ? ((size_t) N * 4u) : ((size_t) N * 2u);
            const size_t dh_bytes = draft_vocab.size() * row_bytes;
            if (cudaMalloc((void**) &impl_->dhead, dh_bytes) != cudaSuccess) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
                impl_->vram -= impl_->dvocab_bytes;
                impl_->dvocab_bytes = 0;
                err = "dflash2_poly: draft head subset does not fit in VRAM";
                return false;
            }
            impl_->vram += dh_bytes;
            impl_->dhead_bytes = dh_bytes;
            try {
                Df2Args a;
                a.p[0] = head_w_dev;
                a.p[1] = impl_->dvocab;
                a.p[2] = impl_->dhead;
                a.i64[0] = (int64_t) row_bytes;
                a.i64[1] = (int64_t) draft_vocab.size();
                const gpu::metal::Access m[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sz[3] = {0u, dv_bytes, dh_bytes};
                run_df2("df2_gather_rows", a, impl_->cs, {uint32_t(draft_vocab.size()), 1, 1}, 256,
                        {a.p, 3, true, nullptr, m, sz});
                cudaStreamSynchronize(impl_->cs);
            } catch (const std::exception& ex) {
                err = std::string("dflash2_poly: draft head gather failed: ") + ex.what();
                return false;
            }
            active_head = impl_->dhead;
        }
    }

    if ((active_rows + kTopBlocks - 1) / kTopBlocks > kTopChunkMax) {
        err = "dflash2_poly: head_rows exceeds top-k capacity";
        return false;
    }
    const size_t logits_bytes = (size_t) kMaxDrafts * (size_t) active_rows * sizeof(float);
    if (cudaMalloc((void**) &impl_->logits, logits_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating draft logits buffer";
        return false;
    }
    impl_->vram += logits_bytes;
    impl_->logits_bytes = logits_bytes;
    impl_->head_w = active_head;
    impl_->head_type = head_type;
    impl_->n_dvocab = active_rows;
    impl_->head_scale = head_scale;
    impl_->bound_head = true;
    return true;
}

void DFlash2Drafter::reset() {
    if (!impl_->loaded) return;
    if (impl_->early_inflight) {
        (void) cudaStreamSynchronize(impl_->commit_cs);
        impl_->early_inflight = false;
    }
    if (impl_->ctx_pending) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->ctx_pending = false;
    }
    ++impl_->epoch;
    if (impl_->epoch == 0) {
        cudaMemsetAsync(impl_->tag, 0xff, (size_t) kRing * sizeof(int64_t), impl_->cs);
        cudaStreamSynchronize(impl_->cs);
        impl_->epoch = 1;
    }
}

bool DFlash2Drafter::early_commit_sync(std::string& err) {
    if (!impl_->early_inflight) return true;
    if (cudaStreamSynchronize(impl_->commit_cs) != cudaSuccess) {
        err = std::string("dflash2_poly: early_commit_sync: ") + cudaGetErrorString(cudaGetLastError());
        impl_->early_inflight = false;
        return false;
    }
    impl_->early_inflight = false;
    return true;
}

void DFlash2Drafter::wait_early_commit(void* stream) {
    if (!impl_->early_inflight || !impl_->ev_commit_done) return;
    (void) cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), impl_->ev_commit_done, 0);
}

bool DFlash2Drafter::warm_commit(std::string& err) {
    if (!impl_->loaded || !impl_->commit_cs || !impl_->landing) {
        err = "dflash2_poly: warm_commit requires loaded drafter";
        return false;
    }
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    const int max_cap = impl_->chain_on ? kLandingRows : kMaxRows;
    for (int i = 0; i < max_cap; ++i) impl_->h_cmeta[i] = i;
    impl_->h_cmeta[18] = impl_->epoch;
    if (impl_->graphs_on) {
        for (int n = 1; n <= max_cap; ++n) {
            if (!impl_->capture_commit_graph(n, impl_->landing, err)) return false;
        }
    }
    reset();
    return true;
}

bool DFlash2Drafter::commit_after(void* ev_after, const float* taps_dev, int n, int64_t pos0, std::string& err) {
    if (!impl_->loaded || !impl_->commit_cs) {
        err = "dflash2_poly: commit_after requires loaded drafter";
        return false;
    }
    if (n < 1 || n > kLandingRows || !taps_dev || pos0 < 0) {
        err = "dflash2_poly: invalid commit_after arguments";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity";
        return false;
    }
    if (!early_commit_sync(err)) return false;
    if (!context_wait(err)) return false;
    if (ev_after) {
        const cudaError_t we = cudaStreamWaitEvent(impl_->commit_cs, static_cast<cudaEvent_t>(ev_after), 0);
        if (we != cudaSuccess) {
            err = std::string("dflash2_poly: commit_after wait: ") + cudaGetErrorString(we);
            return false;
        }
    }
    for (int i = 0; i < kLandingRows; ++i) impl_->h_cmeta[i] = (i < n) ? (int32_t) (pos0 + i) : -1;
    impl_->h_cmeta[18] = impl_->epoch;
    if (impl_->graphs_on && impl_->commit_exec[n] && impl_->commit_taps == taps_dev) {
        const cudaError_t le = cudaGraphLaunch(impl_->commit_exec[n], impl_->commit_cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: commit graph launch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        impl_->launch_copy_cmeta(impl_->commit_cs);
        if (!impl_->record_context_with_meta(taps_dev, n, impl_->d_cmeta, impl_->commit_cs, err, true)) return false;
    }
    const cudaError_t re = cudaEventRecord(impl_->ev_commit_done, impl_->commit_cs);
    if (re != cudaSuccess) {
        err = std::string("dflash2_poly: commit event record: ") + cudaGetErrorString(re);
        return false;
    }
    impl_->early_inflight = true;
    return true;
}

bool DFlash2Drafter::has_device_embed() const {
    return impl_->bound_embed && impl_->embed_kind != Impl::EmbedKind::kHostFn;
}

bool DFlash2Drafter::draft_fused_after_window(const float* taps_dev, int t, const void* d_picks,
                                              const int32_t* d_win_tok, int64_t pos0, void* target_stream,
                                              std::string& err, const PolyTreeSpec* d_tree) {
    if (!loaded() || !bound() || !has_device_embed()) {
        err = "dflash2_poly: fused draft requires device-side token embedding";
        return false;
    }
    const int t_min = d_tree ? 2 : 1;
    const int t_max = d_tree ? kMaxTreeNodes : kMaxRows;
    if (t < t_min || t > t_max || !taps_dev || !d_picks || !d_win_tok || pos0 < 0 || !target_stream) {
        err = "dflash2_poly: invalid fused draft arguments";
        return false;
    }
    const int max_acc = d_tree ? std::min(t, kMaxRows) : t;
    if (!impl_->cfg.use_sliding_window && pos0 + max_acc > kRing) {
        err = "dflash2_poly: fused context exceeds ring capacity";
        return false;
    }
    if (!context_wait(err)) return false;
    wait_early_commit(target_stream);
    cudaStream_t tst = static_cast<cudaStream_t>(target_stream);
    if (d_tree) {
        if (!impl_->ensure_fused_tree_scratch(err)) return false;
        if (impl_->graphs_on && !impl_->fused_tree_exec) {
            if (!early_commit_sync(err)) return false;
            if (!impl_->capture_fused_tree_graph(err)) return false;
        }
        q4_df2_eval_accept_tree(static_cast<const Likeliest*>(d_picks), d_win_tok, d_tree, impl_->d_meta,
                                impl_->d_acc, impl_->d_cpath, t, pos0, impl_->epoch, impl_->cfg.mask_token_id,
                                target_stream);
        impl_->launch_gather_taps_path(taps_dev, t, tst);
        if (impl_->graphs_on && impl_->fused_tree_exec) {
            const cudaError_t le = cudaGraphLaunch(impl_->fused_tree_exec, tst);
            if (le != cudaSuccess) {
                err = std::string("dflash2_poly: fused tree graph launch: ") + cudaGetErrorString(le);
                return false;
            }
        } else {
            const bool save_spec = impl_->chain_on && !impl_->tree_on && impl_->cfg.block_size >= 2;
            impl_->launch_rope_table(impl_->d_meta, 2 * kMaxRows, impl_->rt_ctx, tst);
            if (!impl_->record_context_with_meta(impl_->taps_compact, kMaxRows, impl_->d_meta, tst, err, false))
                return false;
            if (!impl_->record_block(tst, err, false, 0, save_spec, 0)) return false;
        }
        ++rounds;
        return true;
    }
    if (impl_->graphs_on && (!impl_->fused_exec[t] || impl_->fused_taps != taps_dev)) {
        // Pre-capture on idle drafter stream cs before queuing on target_stream.
        if (!early_commit_sync(err)) return false;
        if (!impl_->capture_fused_graph(t, taps_dev, err)) return false;
    }
    q4_df2_eval_accept(static_cast<const Likeliest*>(d_picks), d_win_tok, impl_->d_meta, impl_->d_acc, t, pos0,
                       impl_->epoch, impl_->cfg.mask_token_id, target_stream);
    if (impl_->graphs_on && impl_->fused_exec[t] && impl_->fused_taps == taps_dev) {
        const cudaError_t le = cudaGraphLaunch(impl_->fused_exec[t], tst);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: fused graph launch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        const bool save_spec = impl_->chain_on && !impl_->tree_on && impl_->cfg.block_size >= 2;
        impl_->launch_rope_table(impl_->d_meta, 2 * kMaxRows, impl_->rt_ctx, tst);
        if (!impl_->record_context_with_meta(taps_dev, t, impl_->d_meta, tst, err, false)) return false;
        if (!impl_->record_block(tst, err, false, 0, save_spec, 0)) return false;
    }
    ++rounds;
    return true;
}

void DFlash2Drafter::read_fused_draft(int32_t* drafts, float* probs, int* right_out, int32_t* anchor_out) {
    impl_->early_inflight = false;
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    if (impl_->tree_on && impl_->h_tree) {
        const int cap = output_drafts();
        const int out_n = std::clamp(int(impl_->h_tree->n) - 1, 0, cap);
        for (int i = 0; i < cap; ++i) {
            if (i < out_n) {
                if (drafts) drafts[i] = impl_->h_out[i];
                if (probs) probs[i] = hp[i];
            } else {
                if (drafts) drafts[i] = 0;
                if (probs) probs[i] = 0.0f;
            }
        }
    } else {
        const int k_max = impl_->cfg.block_size - 1;
        for (int i = 0; i < k_max; ++i) {
            if (i < impl_->ndraft) {
                if (drafts) drafts[i] = impl_->h_out[i];
                if (probs) probs[i] = hp[i];
            } else {
                if (drafts) drafts[i] = 0;
                if (probs) probs[i] = 0.0f;
            }
        }
    }
    if (right_out && impl_->h_acc) *right_out = impl_->h_acc[0];
    if (anchor_out && impl_->h_acc) *anchor_out = impl_->h_acc[1];
}

bool DFlash2Drafter::context_wait(std::string& err) {
    if (!impl_->ctx_pending) return true;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context_wait: ") + cudaGetErrorString(cudaGetLastError());
        impl_->ctx_pending = false;
        return false;
    }
    impl_->ctx_pending = false;
    return true;
}

bool DFlash2Drafter::context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (n <= 0) return true;
    if (pos0 < 0) { err = "dflash2_poly: negative pos0"; return false; }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (n > kLandingRows) {
        err = "dflash2_poly: context_async supports at most 16 rows";
        return false;
    }
    if (!early_commit_sync(err)) return false;
    if (!context_wait(err)) return false;
    for (int i = 0; i < (int) n; ++i) impl_->h_meta[i] = (int32_t) (pos0 + i);
    impl_->h_meta[18] = impl_->epoch;
    impl_->launch_copy_meta(impl_->cs);
    if (!impl_->record_context(taps_dev, (int) n, impl_->cs, err, true)) return false;
    impl_->ctx_pending = true;
    return true;
}

bool DFlash2Drafter::context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (n <= 0) return true;
    if (pos0 < 0) { err = "dflash2_poly: negative pos0"; return false; }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!early_commit_sync(err)) return false;
    if (!context_wait(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);

    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }

    impl_->h_meta[18] = impl_->epoch;
    impl_->launch_copy_meta(impl_->cs);

    if (n > kMaxRows && impl_->ensure_ctx_batch()) {
        auto* cb = impl_->ctx_batch;
        constexpr int kB = Impl::CtxBatch::kB;
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            {
                Df2Args a;
                a.p[0] = cb->pos;
                a.n[0] = (int32_t) (pos0 + off);
                a.n[1] = m;
                const gpu::metal::Access md[1] = {gpu::metal::Access::W};
                const size_t sz[1] = {size_t(m) * 4u};
                run_df2("df2_iota_pos", a, impl_->cs, {grid_div(m, 256), 1, 1}, 256,
                        {a.p, 1, true, nullptr, md, sz});
            }
            impl_->launch_rope_table(cb->pos, m, cb->rt, impl_->cs);
            if (!bf16) impl_->launch_quant_rows(src, tap_n, cb->xqc, cb->xdc, m, impl_->cs);
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {cb->fcy};
            impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs);
            impl_->launch_rms_quant(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                    impl_->cfg.rms_norm_eps, bf16 ? nullptr : cb->xqc,
                                    bf16 ? nullptr : cb->xdc, m, impl_->cs);
            if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc, impl_->cs,
                                          err))
                return false;
            off += m;
        }
    } else {
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kMaxRows, n - off);
            for (int i = 0; i < m; ++i) impl_->h_meta[i] = (int32_t) (pos0 + off + i);
            impl_->h_meta[18] = impl_->epoch;
            impl_->launch_copy_meta(impl_->cs);
            if (!impl_->record_context(taps_dev + off * (int64_t) tap_n, m, impl_->cs, err, true)) return false;
            if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            off += m;
        }
    }

    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DFlash2Drafter::prepare(const float* taps_dev, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before prepare()";
        return false;
    }
    if (!impl_->graphs_on) return true;
    const Clock::time_point t0 = Clock::now();
    if (impl_->graph_taps != taps_dev) {
        impl_->drop_graphs();
        impl_->graph_taps = taps_dev;
    }
    for (int n = 0; n <= kMaxRows; ++n) {
        if (!impl_->capture_graph(n, taps_dev, err)) return false;
    }
    if (chain_supported()) {
        if (!impl_->capture_chain_graph(err)) return false;
    }
    ms_capture += ms_since(t0);
    return true;
}

bool DFlash2Drafter::draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before draft()";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows) {
        err = "dflash2_poly: n_new must be in 0..8";
        return false;
    }
    if (n_new > 0 && taps_dev == nullptr) {
        err = "dflash2_poly: taps_dev is null with n_new > 0";
        return false;
    }
    if (!context_wait(err)) return false;
    wait_early_commit(impl_->cs);

    impl_->launch_t0 = Clock::now();
    const int64_t s = pos0 + n_new;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && s > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    const int B = impl_->cfg.block_size;

    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[i] = (int32_t) (i < n_new ? (pos0 + i) : pos0);
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[8 + i] = (int32_t) (s + i);
    impl_->h_meta[16] = anchor;
    impl_->h_meta[17] = (int32_t) s;
    impl_->h_meta[18] = impl_->epoch;
    impl_->h_meta[24] = anchor;
    for (int i = 1; i < kMaxRows; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;
    (void) B;

    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor, impl_->h_anchor_emb);
    }

    const bool use_graph = impl_->graphs_on && (n_new == 0 || taps_dev != nullptr);
    if (use_graph) {
        if (n_new > 0 && impl_->graph_taps != taps_dev) {
            impl_->drop_graphs();
            impl_->graph_taps = taps_dev;
        }
        if (!impl_->exec[n_new]) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_graph(n_new, taps_dev, err)) return false;
            ms_capture += ms_since(tc);
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        const cudaError_t le = cudaGraphLaunch(impl_->exec[n_new], impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    } else {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        if (!impl_->record_round(taps_dev, n_new, impl_->cs, err)) return false;
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    }

    impl_->launched = true;
    return true;
}

bool DFlash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!impl_->launched) {
        err = "dflash2_poly: draft_finish() without draft_launch()";
        return false;
    }
    impl_->launched = false;
    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    impl_->early_inflight = false;
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    if (impl_->tree_on && impl_->h_tree) {
        const int cap = output_drafts();
        const int out_n = std::clamp(int(impl_->h_tree->n) - 1, 0, cap);
        for (int i = 0; i < cap; ++i) {
            if (i < out_n) {
                if (drafts) drafts[i] = impl_->h_out[i];
                if (probs) probs[i] = hp[i];
            } else {
                if (drafts) drafts[i] = 0;
                if (probs) probs[i] = 0.0f;
            }
        }
    } else {
        const int k_max = impl_->cfg.block_size - 1;
        for (int i = 0; i < k_max; ++i) {
            if (i < impl_->ndraft) {
                if (drafts) drafts[i] = impl_->h_out[i];
                if (probs) probs[i] = hp[i];
            } else {
                if (drafts) drafts[i] = 0;
                if (probs) probs[i] = 0.0f;
            }
        }
    }
    if (impl_->timing) {
        float g = 0.0f;
        cudaEventElapsedTime(&g, impl_->ev_a, impl_->ev_b);
        ms_gpu += g;
    }
    ms_draft += ms_since(impl_->launch_t0);
    ++rounds;
    return true;
}

bool DFlash2Drafter::draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts,
                           float* probs, std::string& err) {
    return draft_launch(taps_dev, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

bool DFlash2Drafter::copy_slot(int from_slot, int to_slot, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: copy_slot requires loaded drafter";
        return false;
    }
    if (from_slot < 0 || from_slot >= kMaxBatchSlots || to_slot < 0 || to_slot >= kMaxBatchSlots) {
        err = "dflash2_poly: copy_slot index out of range";
        return false;
    }
    if (from_slot == to_slot) return true;
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: copy_slot sync failed";
        return false;
    }
    if (from_slot > 0 && !impl_->extra_slots[from_slot].owned) {
        reset_slot(to_slot);
        return true;
    }
    if (!impl_->ensure_slot(to_slot, err)) return false;
    const size_t ring_bytes = size_t(kRing) * size_t(impl_->cfg.num_kv_heads) * size_t(kHd) * sizeof(float);
    const size_t tag_bytes = size_t(kRing) * sizeof(int64_t);
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
        if (cudaMemcpyAsync(impl_->slot_kring(to_slot, l), impl_->slot_kring(from_slot, l), ring_bytes,
                            cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess ||
            cudaMemcpyAsync(impl_->slot_vring(to_slot, l), impl_->slot_vring(from_slot, l), ring_bytes,
                            cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess) {
            err = "dflash2_poly: copy_slot KV ring D2D copy failed";
            return false;
        }
    }
    if (cudaMemcpyAsync(impl_->slot_tag(to_slot), impl_->slot_tag(from_slot), tag_bytes,
                        cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: copy_slot tag D2D copy failed";
        return false;
    }
    impl_->slot_epoch(to_slot) = impl_->slot_epoch(from_slot);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: copy_slot final sync failed";
        return false;
    }
    return true;
}

void DFlash2Drafter::reset_slot(int slot) {
    if (!impl_->loaded || slot < 0 || slot >= kMaxBatchSlots) return;
    if (slot == 0) {
        reset();
        return;
    }
    if (!impl_->extra_slots[slot].owned) return;
    if (impl_->ctx_pending) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->ctx_pending = false;
    }
    int32_t& ep = impl_->extra_slots[slot].epoch;
    ++ep;
    if (ep == 0) {
        cudaMemsetAsync(impl_->extra_slots[slot].tag, 0xff, size_t(kRing) * sizeof(int64_t), impl_->cs);
        cudaStreamSynchronize(impl_->cs);
        ep = 1;
    }
}

bool DFlash2Drafter::context_slot(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (slot == 0) return context(taps_dev, n, pos0, err);
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (slot < 0 || slot >= kMaxBatchSlots) { err = "dflash2_poly: context_slot index out of range"; return false; }
    if (n <= 0) return true;
    if (pos0 < 0) { err = "dflash2_poly: negative pos0"; return false; }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!early_commit_sync(err)) return false;
    if (!context_wait(err)) return false;
    if (!impl_->ensure_slot(slot, err)) return false;

    const Clock::time_point t0 = Clock::now();
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);

    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }

    impl_->h_meta[18] = impl_->slot_epoch(slot);
    impl_->launch_copy_meta(impl_->cs);

    if (n > kMaxRows && impl_->ensure_ctx_batch()) {
        auto* cb = impl_->ctx_batch;
        constexpr int kB = Impl::CtxBatch::kB;
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            {
                Df2Args a;
                a.p[0] = cb->pos;
                a.n[0] = (int32_t) (pos0 + off);
                a.n[1] = m;
                const gpu::metal::Access md[1] = {gpu::metal::Access::W};
                const size_t sz[1] = {size_t(m) * 4u};
                run_df2("df2_iota_pos", a, impl_->cs, {grid_div(m, 256), 1, 1}, 256,
                        {a.p, 1, true, nullptr, md, sz});
            }
            impl_->launch_rope_table(cb->pos, m, cb->rt, impl_->cs);
            if (!bf16) impl_->launch_quant_rows(src, tap_n, cb->xqc, cb->xdc, m, impl_->cs);
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {cb->fcy};
            impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs);
            impl_->launch_rms_quant(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                    impl_->cfg.rms_norm_eps, bf16 ? nullptr : cb->xqc,
                                    bf16 ? nullptr : cb->xdc, m, impl_->cs);
            if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc,
                                          impl_->cs, err, impl_->d_meta + 18, slot))
                return false;
            off += m;
        }
    } else {
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kMaxRows, n - off);
            for (int i = 0; i < m; ++i) impl_->h_meta[i] = (int32_t) (pos0 + off + i);
            impl_->h_meta[18] = impl_->slot_epoch(slot);
            impl_->launch_copy_meta(impl_->cs);
            if (!impl_->record_context(taps_dev + off * (int64_t) tap_n, m, impl_->cs, err, true, slot)) return false;
            if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: context_slot sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            off += m;
        }
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context_slot sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DFlash2Drafter::draft_slot(int slot, const float* taps_dev, int n_new, int64_t pos0, int32_t anchor,
                                int32_t* drafts, float* probs, std::string& err) {
    if (slot == 0) return draft(taps_dev, n_new, pos0, anchor, drafts, probs, err);
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before draft_slot()";
        return false;
    }
    if (slot < 0 || slot >= kMaxBatchSlots) {
        err = "dflash2_poly: draft_slot index out of range";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows) {
        err = "dflash2_poly: n_new must be in 0..8";
        return false;
    }
    if (n_new > 0 && taps_dev == nullptr) {
        err = "dflash2_poly: taps_dev is null with n_new > 0";
        return false;
    }
    const int64_t s = pos0 + n_new;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && s > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    if (!impl_->ensure_slot(slot, err)) return false;

    impl_->launch_t0 = Clock::now();
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[i] = (int32_t) (i < n_new ? (pos0 + i) : pos0);
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[8 + i] = (int32_t) (s + i);
    impl_->h_meta[16] = anchor;
    impl_->h_meta[17] = (int32_t) s;
    impl_->h_meta[18] = impl_->slot_epoch(slot);
    impl_->h_meta[24] = anchor;
    for (int i = 1; i < kMaxRows; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;
    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor, impl_->h_anchor_emb);
    }

    if (!impl_->record_round(taps_dev, n_new, impl_->cs, err, slot)) return false;
    impl_->launched = true;
    return draft_finish(drafts, probs, err);
}

float* DFlash2Drafter::batch_landing(std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: batch_landing requires loaded drafter";
        return nullptr;
    }
    if (!impl_->batch_landing_buf) {
        const size_t tap_n = std::max<size_t>(impl_->cfg.tap_layers.size(), 1) * size_t(impl_->cfg.hidden_size);
        const size_t bytes = size_t(kBatchLandingRows) * tap_n * sizeof(float);
        if (cudaMalloc((void**) &impl_->batch_landing_buf, bytes) != cudaSuccess) {
            err = "dflash2_poly: failed allocating batch_landing buffer";
            return nullptr;
        }
        impl_->vram += bytes;
    }
    return impl_->batch_landing_buf;
}

bool DFlash2Drafter::draft_batch(const float* batch_taps_dev, const BatchSlotReq* reqs, int n_reqs,
                                 int32_t* drafts_out, float* probs_out, int stride_drafts, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before draft_batch()";
        return false;
    }
    if (!reqs || n_reqs < 1 || n_reqs > kMaxBatchReqs) {
        err = "dflash2_poly: draft_batch requires 1..8 requests";
        return false;
    }
    if (stride_drafts < impl_->ndraft) {
        err = "dflash2_poly: draft_batch stride_drafts < max_drafts()";
        return false;
    }
    if (!early_commit_sync(err) || !context_wait(err)) return false;

    int total_ctx = 0;
    int max_src_row = 0;
    int n_ctx_slots = 0;
    for (int i = 0; i < n_reqs; ++i) {
        const auto& r = reqs[i];
        if (r.slot < 0 || r.slot >= kMaxBatchSlots) {
            err = "dflash2_poly: draft_batch slot out of range";
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (reqs[j].slot == r.slot) {
                err = "dflash2_poly: draft_batch duplicate slot";
                return false;
            }
        }
        if (r.n_new < 0 || r.n_new > kMaxRows || r.pos0 < 0) {
            err = "dflash2_poly: draft_batch invalid n_new or pos0";
            return false;
        }
        const int64_t s = r.pos0 + r.n_new;
        if (!impl_->cfg.use_sliding_window && s > kRing) {
            err = "dflash2_poly: draft_batch context length exceeds ring capacity";
            return false;
        }
        if (r.n_new > 0) {
            if (!batch_taps_dev || r.row_off < 0 || r.row_off + r.n_new > kBatchLandingRows) {
                err = "dflash2_poly: draft_batch invalid batch_taps_dev or row_off";
                return false;
            }
            max_src_row = std::max(max_src_row, r.row_off + r.n_new - 1);
            total_ctx += r.n_new;
            ++n_ctx_slots;
        }
        if (!impl_->ensure_slot(r.slot, err)) return false;
    }
    if (total_ctx > kBatchLandingRows) {
        err = "dflash2_poly: draft_batch total n_new exceeds kBatchLandingRows";
        return false;
    }
    if (!impl_->ensure_batch_work(n_reqs, err)) return false;

    const Clock::time_point t0 = Clock::now();
    auto* bw = impl_->batch_work;
    const Config& C = impl_->cfg;
    const int B = C.block_size;
    const int N = C.hidden_size;
    const int I = C.intermediate_size;
    const int HQ = C.num_heads * kHd;
    const int KV = C.num_kv_heads * kHd;
    const int TAP_N = (int) C.tap_layers.size() * N;
    const int G = C.conv_group_size;
    const int dyn_stride = 2 * C.conv_kernel_size * (N / G);
    const int dyn_half = C.conv_kernel_size * (N / G);
    const int R = C.selector_rank;
    const int nd = impl_->ndraft;
    const int M = n_reqs * B;
    const int D = n_reqs * nd;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);
    cudaStream_t st = impl_->cs;

    int ctx_off[kMaxBatchReqs]{};
    {
        int cur_ctx = 0;
        for (int i = 0; i < n_reqs; ++i) {
            const auto& r = reqs[i];
            ctx_off[i] = cur_ctx;
            for (int k = 0; k < r.n_new; ++k) {
                bw->h_ctx_map[cur_ctx] = r.row_off + k;
                bw->h_ctx_pos[cur_ctx] = (int32_t) (r.pos0 + k);
                ++cur_ctx;
            }
            const int64_t s = r.pos0 + r.n_new;
            bw->h_slot_meta[i * 4 + 0] = r.anchor;
            bw->h_slot_meta[i * 4 + 1] = (int32_t) s;
            bw->h_slot_meta[i * 4 + 2] = impl_->slot_epoch(r.slot);
            bw->h_slot_meta[i * 4 + 3] = 0;
            for (int j = 0; j < B; ++j) {
                bw->h_blk_pos[i * B + j] = (int32_t) (s + j);
                bw->h_blk_tok[i * B + j] = (j == 0) ? r.anchor : C.mask_token_id;
            }
            if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
                impl_->host_embed_fn(r.anchor, bw->h_anchors + size_t(i) * size_t(N));
            }
        }
    }

    bool stream_dirty = false;
    struct DirtySyncGuard {
        cudaStream_t st;
        bool& dirty;
        ~DirtySyncGuard() {
            if (dirty && st) (void) cudaStreamSynchronize(st);
        }
    } dirty_sync{st, stream_dirty};

    try {
        // ---- Step A: Batched context ingest across all slots with n_new > 0 ----
        if (total_ctx > 0) {
            stream_dirty = true;
            {
                Df2Args a;
                a.p[0] = batch_taps_dev;
                a.p[1] = bw->d_ctx_map;
                a.p[2] = bw->ctx_taps;
                a.n[0] = TAP_N;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                     gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(max_src_row + 1) * size_t(TAP_N) * 4u,
                                         size_t(total_ctx) * 4u,
                                         size_t(total_ctx) * size_t(TAP_N) * 4u};
                run_df2("df2_gather_taps_rows", a, st, {grid_div(TAP_N, 256), uint32_t(total_ctx), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            }
            impl_->launch_rope_table(bw->d_ctx_pos, total_ctx, bw->rt_ctx, st);
            if (!bf16) impl_->launch_quant_rows(bw->ctx_taps, TAP_N, bw->xqc, bw->xdc, total_ctx, st);
            {
                const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
                float* fco[1] = {bw->fcy};
                impl_->launch_gemm(fcm, fco, 1, bw->ctx_taps, bw->xqc, bw->xdc, total_ctx, st);
            }
            impl_->launch_rms_quant(bw->fcy, impl_->hidden_norm, bf16 ? bw->hctx : nullptr, N, C.rms_norm_eps,
                                    bf16 ? nullptr : bw->xqc, bf16 ? nullptr : bw->xdc, total_ctx, st);

            const size_t kv_ring_b = size_t(kRing) * size_t(C.num_kv_heads) * size_t(kHd) * 4u;
            for (int l = 0; l < C.num_layers; ++l) {
                const Impl::LayerWeights& L = impl_->layers[(size_t) l];
                const Impl::MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                float* os[2] = {bw->kc, bw->vc};
                impl_->launch_gemm(ms, os, 2, bw->hctx, bw->xqc, bw->xdc, total_ctx, st);

                gpu::metal::ParallelScope par_kv(static_cast<gpu::Stream>(st), n_ctx_slots > 1);
                for (int i = 0; i < n_reqs; ++i) {
                    const int nn = reqs[i].n_new;
                    if (nn <= 0) continue;
                    const int c0 = ctx_off[i];
                    const size_t kv_b = size_t(nn) * size_t(KV) * 4u;
                    Df2Args a;
                    a.p[0] = bw->kc + size_t(c0) * size_t(KV);
                    a.p[1] = bw->vc + size_t(c0) * size_t(KV);
                    a.p[2] = L.k_norm;
                    a.p[3] = bw->d_ctx_pos + c0;
                    a.p[4] = bw->rt_ctx + size_t(c0) * 128u;
                    a.p[5] = impl_->slot_kring(reqs[i].slot, l);
                    a.p[6] = impl_->slot_vring(reqs[i].slot, l);
                    a.p[7] = (l == 0) ? impl_->slot_tag(reqs[i].slot) : nullptr;
                    a.p[8] = bw->d_slot_meta + i * 4 + 2;
                    a.n[0] = kRing;
                    a.n[1] = C.num_kv_heads;
                    a.f[0] = C.rms_norm_eps;
                    const gpu::metal::Access modes[9] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
                    const size_t sizes[9] = {
                        kv_b, kv_b, size_t(kHd) * 4u, size_t(nn) * 4u, size_t(nn) * 128u * 4u,
                        kv_ring_b, kv_ring_b, (l == 0) ? size_t(kRing) * 8u : 0u, 4u};
                    run_df2("df2_kv_ring", a, st, {uint32_t(nn), uint32_t(C.num_kv_heads), 1}, kHd,
                            {a.p, 9, true, nullptr, modes, sizes});
                }
            }
        }

        // ---- Step B + Step C: Batched drafter forward (M = n_reqs * B) + LM Head / Top-K / Selector (D = n_reqs * nd) ----
        auto emit_step_bc = [&]() -> bool {
            impl_->launch_rope_table(bw->d_blk_pos, M, bw->rt_blk, st);

            if (impl_->embed_kind == Impl::EmbedKind::kDeviceBuf) {
                Df2Args a;
                a.p[0] = impl_->tok_embd_dev;
                a.p[1] = bw->d_blk_tok;
                a.p[2] = bw->h;
                a.i64[0] = impl_->tok_embd_vocab;
                a.n[0] = (int) impl_->tok_embd_type;
                a.n[1] = N;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {0u, size_t(M) * 4u, size_t(M) * size_t(N) * 4u};
                run_df2("df2_embed_gather", a, st, {grid_div(N, 256), uint32_t(M), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else if (impl_->embed_kind == Impl::EmbedKind::kCallback) {
                impl_->embed_fn(bw->d_blk_tok, M, bw->h, st);
            } else if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
                Df2Args a;
                a.p[0] = bw->m_anchors;
                a.p[1] = impl_->mask_emb_dev;
                a.p[2] = bw->h;
                a.n[0] = N;
                a.n[1] = B;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(n_reqs) * size_t(N) * 4u, size_t(N) * 4u, size_t(M) * size_t(N) * 4u};
                run_df2("df2_host_embed_fill_batch", a, st, {grid_div(N, 256), uint32_t(n_reqs), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else {
                err = "dflash2_poly: embedding not bound";
                return false;
            }

            impl_->launch_rms_quant(bw->h, impl_->layers[0].input_norm, bw->xn, N, C.rms_norm_eps,
                                    bf16 ? nullptr : bw->xqp, bf16 ? nullptr : bw->xdp, M, st);

            const size_t n_tiles = size_t(C.num_kv_heads) * size_t((C.num_heads / C.num_kv_heads) / 4);
            const size_t part_per_req = size_t(kMaxAttnChunks) * n_tiles * 32u * 130u;

            for (int l = 0; l < C.num_layers; ++l) {
                const Impl::LayerWeights& L = impl_->layers[(size_t) l];
                {
                    const Impl::MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {bw->dyn};
                    impl_->launch_gemm(m, y, 1, bw->xn, bw->xqp, bw->xdp, M, st);
                }
                impl_->launch_conv_quant(bw->xn, bw->dyn, dyn_stride, L.attn_conv_base, N, G,
                                         bf16 ? bw->xc : nullptr, bf16 ? nullptr : bw->xqp,
                                         bf16 ? nullptr : bw->xdp, M, st, B);
                {
                    const Impl::MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {bw->q, bw->k, bw->v};
                    impl_->launch_gemm(m, y, 3, bw->xc, bw->xqp, bw->xdp, M, st);
                }
                {
                    Df2Args a;
                    a.p[0] = bw->q;
                    a.p[1] = bw->k;
                    a.p[2] = L.q_norm;
                    a.p[3] = L.k_norm;
                    a.p[4] = bw->rt_blk;
                    a.p[5] = bw->qn;
                    a.p[6] = bw->kblk;
                    a.n[0] = C.num_heads;
                    a.n[1] = C.num_kv_heads;
                    a.f[0] = C.rms_norm_eps;
                    const size_t qb = size_t(M) * size_t(HQ) * 4u;
                    const size_t kb = size_t(M) * size_t(KV) * 4u;
                    const gpu::metal::Access modes[7] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                        gpu::metal::Access::W};
                    const size_t sizes[7] = {qb, kb, size_t(kHd) * 4u, size_t(kHd) * 4u,
                                             size_t(M) * 128u * 4u, qb, kb};
                    run_df2("df2_norm_rope_qk", a, st,
                            {uint32_t(M), uint32_t(C.num_heads + C.num_kv_heads), 1}, kHd,
                            {a.p, 7, true, nullptr, modes, sizes});
                }
                // Two separate ParallelScope waves: part writes disjoint bw->part slices; merge reads them.
                {
                    gpu::metal::ParallelScope par_part(static_cast<gpu::Stream>(st), n_reqs > 1);
                    for (int i = 0; i < n_reqs; ++i) {
                        impl_->launch_attn_part_slot(
                            l, reqs[i].slot,
                            bw->qn + size_t(i) * size_t(B) * size_t(HQ),
                            bw->kblk + size_t(i) * size_t(B) * size_t(KV),
                            bw->v + size_t(i) * size_t(B) * size_t(KV),
                            bw->d_slot_meta + i * 4 + 1,
                            bw->d_slot_meta + i * 4 + 2,
                            bw->part + size_t(i) * part_per_req,
                            st);
                    }
                }
                {
                    gpu::metal::ParallelScope par_merge(static_cast<gpu::Stream>(st), n_reqs > 1);
                    for (int i = 0; i < n_reqs; ++i) {
                        impl_->launch_attn_merge_slot(
                            bw->part + size_t(i) * part_per_req,
                            bw->d_slot_meta + i * 4 + 1,
                            bw->ao + size_t(i) * size_t(B) * size_t(HQ),
                            bw->xqp + size_t(i) * size_t(B) * size_t(HQ),
                            bw->xdp + size_t(i) * size_t(B) * size_t(HQ >> 5),
                            st);
                    }
                }
                {
                    const Impl::MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {bw->o};
                    impl_->launch_gemm(m, y, 1, bw->ao, bw->xqp, bw->xdp, M, st);
                }
                impl_->launch_conv_rms_quant(bw->o, bw->dyn + dyn_half, dyn_stride, L.attn_conv_base + 2 * N, bw->h,
                                             L.post_attn_norm, bw->xn, N, G, C.rms_norm_eps,
                                             bf16 ? nullptr : bw->xqp, bf16 ? nullptr : bw->xdp, M, st, B);
                {
                    const Impl::MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {bw->dyn};
                    impl_->launch_gemm(m, y, 1, bw->xn, bw->xqp, bw->xdp, M, st);
                }
                impl_->launch_conv_quant(bw->xn, bw->dyn, dyn_stride, L.mlp_conv_base, N, G,
                                         bf16 ? bw->xc : nullptr, bf16 ? nullptr : bw->xqp,
                                         bf16 ? nullptr : bw->xdp, M, st, B);
                {
                    const Impl::MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                    float* y[2] = {bw->gate, bw->up};
                    impl_->launch_gemm(m, y, 2, bw->xc, bw->xqp, bw->xdp, M, st);
                }
                impl_->launch_swiglu_quant(bw->gate, bw->up, I, bf16 ? bw->swi : nullptr,
                                           bf16 ? nullptr : bw->xqp, bf16 ? nullptr : bw->xdp, M, st);
                {
                    const Impl::MatSlot* m[1] = {&L.down_proj};
                    float* y[1] = {bw->mlp};
                    impl_->launch_gemm(m, y, 1, bw->swi, bw->xqp, bw->xdp, M, st);
                }
                const float* next_gamma = (l + 1 < C.num_layers) ? impl_->layers[(size_t) (l + 1)].input_norm
                                                                 : impl_->final_norm;
                float* next_out = (l + 1 < C.num_layers) ? bw->xn : bw->fn;
                const bool quant_next = (!bf16) && (l + 1 < C.num_layers);
                impl_->launch_conv_rms_quant(bw->mlp, bw->dyn + dyn_half, dyn_stride, L.mlp_conv_base + 2 * N, bw->h,
                                             next_gamma, next_out, N, G, C.rms_norm_eps,
                                             quant_next ? bw->xqp : nullptr, quant_next ? bw->xdp : nullptr, M, st, B);
            }

            {
                Df2Args a;
                a.p[0] = bw->fn;
                a.p[1] = bw->fn_mask;
                a.n[0] = N;
                a.n[1] = B;
                a.n[2] = nd;
                const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[2] = {size_t(M) * size_t(N) * 4u, size_t(D) * size_t(N) * 4u};
                run_df2("df2_gather_mask_rows", a, st, {grid_div(N, 256), uint32_t(D), 1}, 256,
                        {a.p, 2, true, nullptr, modes, sizes});
            }
            if (!bf16) impl_->launch_quant_rows(bw->fn_mask, N, bw->xqp, bw->xdp, D, st);
            {
                const Impl::MatSlot* m[1] = {&impl_->sel_proj_w};
                float* y[1] = {bw->hsel};
                impl_->launch_gemm(m, y, 1, bw->fn_mask, bw->xqp, bw->xdp, D, st);
            }
            if (impl_->head_type == 0u) {
                gemv_f32(static_cast<const float*>(impl_->head_w), bw->fn_mask, bw->logits, N, (int) impl_->n_dvocab,
                         (int) impl_->n_dvocab, D, st);
            } else if (impl_->head_type == 30u) {
                gemv_bf16(static_cast<const uint16_t*>(impl_->head_w), bw->fn_mask, bw->logits, N, (int) impl_->n_dvocab,
                          (int) impl_->n_dvocab, D, st);
            } else {
                kernels::native_quantize_q8_1(bw->fn_mask, bw->xq_head, N, D, st);
                const size_t xq_row_b = kernels::native_q8_1_bytes(N);
                if (impl_->head_indexed) {
                    for (int c0 = 0; c0 < D; c0 += 8) {
                        const int nc = std::min(8, D - c0);
                        mmvq_rows_indexed((int) impl_->head_type, impl_->head_w, impl_->dvocab,
                                          bw->xq_head + size_t(c0) * xq_row_b,
                                          bw->logits + size_t(c0) * size_t(impl_->n_dvocab),
                                          N, (int) impl_->n_dvocab, nc, st);
                    }
                } else {
                    const int chunk_lim =
                        std::max(1, kernels::native_mmvq_max_rows((int) impl_->head_type, N, (int) impl_->n_dvocab));
                    for (int c0 = 0; c0 < D; c0 += chunk_lim) {
                        const int nc = std::min(chunk_lim, D - c0);
                        kernels::native_mmvq((int) impl_->head_type, impl_->head_w,
                                             bw->xq_head + size_t(c0) * xq_row_b,
                                             bw->logits + size_t(c0) * size_t(impl_->n_dvocab),
                                             N, (int) impl_->n_dvocab, nc, st);
                    }
                }
            }
            if (impl_->head_scale != 1.0f) {
                axpy(bw->logits, impl_->head_scale, bw->logits, (int) (D * impl_->n_dvocab), false, st);
            }

            float* cval = reinterpret_cast<float*>(bw->topscratch);
            int32_t* cidx = reinterpret_cast<int32_t*>(bw->topscratch + size_t(D) * size_t(kTopBlocks) * size_t(kTopK));
            const size_t top_tmp_b = size_t(D) * size_t(kTopBlocks) * size_t(kTopK) * 4u;
            {
                Df2Args a;
                a.p[0] = bw->logits;
                a.p[1] = cval;
                a.p[2] = cidx;
                a.n[0] = (int) impl_->n_dvocab;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(D) * size_t(impl_->n_dvocab) * 4u, top_tmp_b, top_tmp_b};
                run_df2("df2_topk_part", a, st, {uint32_t(D), uint32_t(kTopBlocks), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            }
            {
                Df2Args a;
                a.p[0] = cval;
                a.p[1] = cidx;
                a.p[2] = impl_->dvocab;
                a.p[3] = bw->topval;
                a.p[4] = bw->toptok;
                const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                     gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[5] = {top_tmp_b, top_tmp_b, impl_->dvocab ? size_t(impl_->n_dvocab) * 4u : 0u,
                                         size_t(D) * size_t(kTopK) * 4u, size_t(D) * size_t(kTopK) * 4u};
                run_df2("df2_topk_merge", a, st, {uint32_t(D), 1, 1}, 256,
                        {a.p, 5, true, nullptr, modes, sizes});
            }
            {
                const size_t cb_b = impl_->cb_q4 ? size_t(C.vocab_size) * size_t(R >> 5) * 18u
                                                 : size_t(C.vocab_size) * size_t(R) * 2u;
                const gpu::metal::Access modes[8] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[8] = {
                    size_t(nd) * size_t(R) * 4u,
                    size_t(nd) * size_t(kTopK) * 4u,
                    size_t(nd) * size_t(kTopK) * 4u,
                    cb_b, cb_b, 4u, 64u, 64u};
                gpu::metal::ParallelScope par_sel(static_cast<gpu::Stream>(st), n_reqs > 1);
                for (int i = 0; i < n_reqs; ++i) {
                    Df2Args a;
                    a.p[0] = bw->hsel + size_t(i) * size_t(nd) * size_t(R);
                    a.p[1] = bw->topval + size_t(i) * size_t(nd) * size_t(kTopK);
                    a.p[2] = bw->toptok + size_t(i) * size_t(nd) * size_t(kTopK);
                    a.p[3] = impl_->pred_cb;
                    a.p[4] = impl_->succ_cb;
                    a.p[5] = bw->d_slot_meta + i * 4 + 0;
                    a.p[6] = bw->d_out + i * 32;
                    a.p[7] = reinterpret_cast<float*>(bw->d_out + i * 32) + 16;
                    a.i64[0] = C.vocab_size;
                    a.n[0] = R;
                    a.n[1] = nd;
                    a.f[0] = C.output_multiplier;
                    a.f[1] = C.logit_softcap;
                    run_df2(impl_->cb_q4 ? "df2_select_q4" : "df2_select_bf16", a, st, {1, 1, 1}, 256,
                            {a.p, 8, true, nullptr, modes, sizes});
                }
            }
            return true;
        };

        const bool want_graph = impl_->graphs_on && impl_->embed_kind != Impl::EmbedKind::kCallback;
        bool launched_graph = false;
        if (want_graph) {
            Impl::BatchGraphKey key{};
            key.n_reqs = n_reqs;
            key.nd = nd;
            key.head_type = impl_->head_type;
            key.head_indexed = impl_->head_indexed;
            key.n_dvocab = impl_->n_dvocab;
            key.embed_kind = static_cast<int>(impl_->embed_kind);
            for (int i = 0; i < n_reqs; ++i) key.slots[i] = reqs[i].slot;

            Impl::BatchGraphEntry* hit = nullptr;
            Impl::BatchGraphEntry* victim = &bw->graphs[0];
            for (auto& e : bw->graphs) {
                if (e.exec && e.key == key) {
                    hit = &e;
                    break;
                }
                if (!e.exec) {
                    victim = &e;
                } else if (victim->exec && e.last_use < victim->last_use) {
                    victim = &e;
                }
            }
            if (!hit) {
                const Clock::time_point tc = Clock::now();
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    bool rec_ok = false;
                    try {
                        rec_ok = emit_step_bc();
                    } catch (...) {
                        rec_ok = false;
                    }
                    cudaGraph_t graph = nullptr;
                    const cudaError_t ce = cudaStreamEndCapture(st, &graph);
                    cudaGraphExec_t gx = nullptr;
                    if (rec_ok && ce == cudaSuccess && graph &&
                        cudaGraphInstantiate(&gx, graph, 0) == cudaSuccess && gx) {
                        cudaGraphDestroy(graph);
                        if (victim->exec) {
                            (void) cudaStreamSynchronize(st);
                            cudaGraphExecDestroy(victim->exec);
                            victim->exec = nullptr;
                        }
                        victim->key = key;
                        victim->exec = gx;
                        hit = victim;
                        ms_capture += ms_since(tc);
                    } else {
                        if (graph) cudaGraphDestroy(graph);
                        if (gx) cudaGraphExecDestroy(gx);
                    }
                }
            }
            if (hit && hit->exec) {
                hit->last_use = ++bw->graph_clock;
                stream_dirty = true;
                if (cudaGraphLaunch(hit->exec, st) == cudaSuccess) {
                    launched_graph = true;
                }
            }
        }
        if (!launched_graph) {
            stream_dirty = true;
            if (!emit_step_bc()) return false;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    stream_dirty = false;
    const cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: draft_batch sync: ") + cudaGetErrorString(se);
        return false;
    }
    for (int i = 0; i < n_reqs; ++i) {
        const int32_t* ht = bw->h_out + i * 32;
        const float* hp = reinterpret_cast<const float*>(ht) + 16;
        for (int j = 0; j < stride_drafts; ++j) {
            if (j < nd) {
                if (drafts_out) drafts_out[i * stride_drafts + j] = ht[j];
                if (probs_out) probs_out[i * stride_drafts + j] = hp[j];
            } else {
                if (drafts_out) drafts_out[i * stride_drafts + j] = 0;
                if (probs_out) probs_out[i * stride_drafts + j] = 0.0f;
            }
        }
    }
    ms_draft += ms_since(t0);
    rounds += n_reqs;
    return true;
}

bool DFlash2Drafter::chain_supported() const {
    return impl_ && impl_->loaded && impl_->bound_embed && impl_->bound_head && impl_->chain_on && !impl_->tree_on &&
           impl_->cfg.block_size >= 2;
}

bool DFlash2Drafter::draft_chain(int64_t pos_blk2, int32_t anchor_blk2, int32_t* drafts2, float* probs2,
                                 std::string& err) {
    if (!chain_supported()) {
        err = "dflash2_poly: chain draft not supported";
        return false;
    }
    if (impl_->launched) {
        err = "dflash2_poly: draft_chain() while Block 1 is still in-flight";
        return false;
    }
    const int B = impl_->cfg.block_size;
    if (pos_blk2 < B - 1) {
        err = "dflash2_poly: invalid pos_blk2";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos_blk2 + B > kRing) {
        err = "dflash2_poly: chain draft exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[8 + i] = (int32_t) (pos_blk2 + i);
    impl_->h_meta[16] = anchor_blk2;
    impl_->h_meta[17] = (int32_t) pos_blk2;
    impl_->h_meta[18] = impl_->epoch;
    impl_->h_meta[19] = 0;
    impl_->h_meta[24] = anchor_blk2;
    for (int i = 1; i < kMaxRows; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;
    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor_blk2, impl_->h_anchor_emb);
    }

    if (impl_->graphs_on) {
        if (!impl_->exec_chain) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_chain_graph(err)) return false;
            ms_capture += ms_since(tc);
        }
        const cudaError_t le = cudaGraphLaunch(impl_->exec_chain, impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: chain cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        if (!impl_->record_round_chain(impl_->cs, err)) return false;
    }
    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: chain draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    const int k_max = B - 1;
    for (int i = 0; i < k_max; ++i) {
        if (i < impl_->ndraft) {
            if (drafts2) drafts2[i] = impl_->h_out[i];
            if (probs2) probs2[i] = hp[i];
        } else {
            if (drafts2) drafts2[i] = 0;
            if (probs2) probs2[i] = 0.0f;
        }
    }
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

void DFlash2Drafter::set_max_drafts(int n) {
    const int lim = impl_->loaded ? (impl_->cfg.block_size - 1) : kMaxDrafts;
    n = std::max(1, std::min(n, lim));
    if (n == impl_->ndraft) return;
    if (impl_->device >= 0) {
        impl_->sync_all_streams();
        impl_->drop_graphs();
    }
    impl_->ndraft = n;
}

int DFlash2Drafter::max_drafts() const { return impl_->ndraft; }

void DFlash2Drafter::set_tree_mode(bool on, float temp, float depth_decay, int max_width, int max_nodes) {
    temp = std::clamp(temp, 0.05f, 4.0f);
    depth_decay = std::clamp(depth_decay, 0.50f, 1.0f);
    max_width = std::clamp(max_width, 1, kMaxTreeDrafts);
    max_nodes = std::clamp(max_nodes, 2, kMaxTreeNodes);
    if (impl_->tree_on == on && impl_->tree_temp == temp && impl_->tree_decay == depth_decay &&
        impl_->tree_max_width == max_width && impl_->tree_max_nodes == max_nodes)
        return;
    if (impl_->device >= 0) {
        impl_->sync_all_streams();
        impl_->drop_graphs();
    }
    impl_->tree_on = on;
    impl_->tree_temp = temp;
    impl_->tree_decay = depth_decay;
    impl_->tree_max_width = max_width;
    impl_->tree_max_nodes = max_nodes;
}

bool DFlash2Drafter::tree_mode() const { return impl_->tree_on; }

int DFlash2Drafter::tree_nodes() const { return impl_->tree_max_nodes; }

int DFlash2Drafter::max_tree_nodes() const { return kMaxTreeNodes; }

int DFlash2Drafter::output_drafts() const {
    return impl_->tree_on ? (std::clamp(impl_->tree_max_nodes, 2, kMaxTreeNodes) - 1) : impl_->ndraft;
}

int DFlash2Drafter::landing_rows() const { return kLandingRows; }

const PolyTreeSpec* DFlash2Drafter::last_tree() const {
    return (impl_->tree_on && impl_->h_tree) ? impl_->h_tree : nullptr;
}

void DFlash2Drafter::set_graphs_enabled(bool on) {
    if (impl_->graphs_on == on) return;
    impl_->graphs_on = on;
    if (!on && impl_->device >= 0) {
        impl_->sync_all_streams();
        impl_->drop_graphs();
    }
}

bool DFlash2Drafter::loaded() const { return impl_->loaded; }
bool DFlash2Drafter::bound() const { return impl_->bound_embed && impl_->bound_head; }
const DFlash2Drafter::Config& DFlash2Drafter::config() const { return impl_->cfg; }
DFlash2Drafter::WeightQuant DFlash2Drafter::weight_quant() const { return impl_->wquant; }
const char* DFlash2Drafter::weight_quant_name() const {
    switch (impl_->wquant) {
    case WeightQuant::kBF16: return "BF16";
    case WeightQuant::kQ8_0: return "Q8_0";
    case WeightQuant::kQ4_0: return "Q4_0";
    default: return "auto";
    }
}
bool DFlash2Drafter::codebook_q4() const { return impl_->cb_q4; }
int DFlash2Drafter::device() const { return impl_->device; }
uint64_t DFlash2Drafter::vram_bytes() const { return impl_->vram; }
float* DFlash2Drafter::landing() const { return impl_->landing; }
void* DFlash2Drafter::stream() const { return impl_->cs; }

bool DFlash2Drafter::debug_final_hidden(std::vector<float>& out, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    const size_t cnt = (size_t) impl_->cfg.block_size * (size_t) impl_->cfg.hidden_size;
    out.resize(cnt);
    if (cudaMemcpy(out.data(), impl_->fn, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2_poly: debug_final_hidden memcpy failed";
        return false;
    }
    return true;
}

bool DFlash2Drafter::debug_topk(std::vector<int32_t>& tok, std::vector<float>& val, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    const size_t cnt = (size_t) impl_->ndraft * kTopK;
    tok.resize(cnt);
    val.resize(cnt);
    if (cudaMemcpy(tok.data(), impl_->toptok, cnt * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(val.data(), impl_->topval, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2_poly: debug_topk memcpy failed";
        return false;
    }
    return true;
}

void DFlash2Drafter::tap_hc_mean(const float* hc_streams, float* out, int64_t out_stride, int n_embd, int hc,
                                 int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0) return;
    Df2Args a;
    a.p[0] = hc_streams;
    a.p[1] = out;
    a.i64[0] = out_stride;
    a.n[0] = n_embd;
    a.n[1] = hc;
    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {size_t(rows) * size_t(hc) * size_t(n_embd) * 4u,
                          (size_t(rows - 1) * size_t(out_stride) + size_t(n_embd)) * 4u};
    run_df2("df2_tap_hc_mean", a, stream, {grid_div(n_embd, 256), uint32_t(rows), 1}, 256,
            {a.p, 2, true, nullptr, m, sz});
}

void DFlash2Drafter::tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride, int n_embd,
                                   int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Df2Args a;
    a.p[0] = src;
    a.p[1] = out;
    a.i64[0] = src_stride;
    a.i64[1] = out_stride;
    a.n[0] = n_embd;
    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {(size_t(rows - 1) * size_t(src_stride) + size_t(n_embd)) * 4u,
                          (size_t(rows - 1) * size_t(out_stride) + size_t(n_embd)) * 4u};
    const bool vec4 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u &&
                      (n_embd & 3) == 0 && (src_stride & 3) == 0 && (out_stride & 3) == 0;
    a.n[1] = vec4 ? 1 : 0;
    const uint32_t gx = vec4 ? grid_div(n_embd >> 2, 256) : grid_div(n_embd, 256);
    run_df2("df2_tap_copy_rows", a, stream, {gx, uint32_t(rows), 1}, 256,
            {a.p, 2, true, nullptr, m, sz});
}

}  // namespace strata::poly
