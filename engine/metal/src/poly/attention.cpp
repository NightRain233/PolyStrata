#include "strata/poly/kernels.hpp"
#include "attention_g3.hpp"
#include "attn_q8_mpp.hpp"
#include "attn_q8_mpp_msl.hpp"
#include "attn_nvfp4_mpp_msl.hpp"
#include "muse_attn_q8_v3_msl.hpp"
#include "muse_attn_q8_v4_msl.hpp"
#include "muse_attn_q8_v5_msl.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_env.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>
namespace strata::poly {
namespace {
struct Args {
    const void* p[11]{};
    int64_t pos=0;
    int dim=0,heads=0,kv=0,rows=0,window=0,ring=0,whole=0,stride=0,rot=0,sections=1,kind=0;
    float scale=0,eps=0;
    int pfx_len=0;
};
static_assert(sizeof(Args)==152);
void run(const char* name,const Args& a,void* stream,gpu::metal::Grid groups,gpu::metal::Resources res={},uint32_t threads=32,size_t shared=0) {
    static const auto source=metal_detail::read_source(STRATA_POLY_ATTENTION_SOURCE);
    metal_detail::dispatch("poly_attention",source,name,a,stream,groups,threads,res,shared);
}
void store(const float* x,void* cache,void* scales,int n,int64_t pos,const long long* at,int rows,int ring,int kind,void* s,int32_t pfx_len=0) {
    if(n<=0 || rows<=0) return;
    if(kind && n%32) throw std::invalid_argument("Q8 KV rows must be a multiple of 32");
    Args a; a.p[0]=x;a.p[1]=cache;a.p[2]=scales;a.p[3]=at;a.dim=n;a.pos=pos;a.rows=rows;a.ring=ring;a.kind=kind;a.pfx_len=pfx_len;
    if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
        const uint64_t out_b=kind?(uint64_t(n/32)*34ULL*rows):(2ULL*uint64_t(n)*rows);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::KvCopy,4ULL*uint64_t(n)*rows+out_b,0);
    }
    const gpu::metal::Access modes[4]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::W,gpu::metal::Access::R};
    const size_t sizes[4]={4ULL*size_t(n)*size_t(rows),0,0,at?16ULL*size_t(rows):0};
    run("poly_store",a,s,{uint32_t((uint64_t(n)*rows+31)/32),1,1},{a.p,4,true,nullptr,modes,sizes});
}
constexpr size_t kAttnSplitFloats=size_t(4)<<20;
void* attn_split_scratch() {
    static void* const scratch=[]() -> void* {
        void* p=nullptr;
        if(gpu::malloc_device_raw(&p,kAttnSplitFloats*4)!=gpu::kSuccess) {
            (void)gpu::get_last_error();
            return nullptr;
        }
        return p;
    }();
    return scratch;
}
std::atomic<int> g_attn128_f16_fast_override{-1};
std::atomic<int> g_attn128_g3_override{-1};
void run_attn128_g3(const float* q,const uint16_t* k,const uint16_t* v,Kvq8 kq,Kvq8 vq,int64_t pos,int rows,
                    float* out,int heads,int kv,float scale,int window,int ring,bool whole,const long long* at,
                    int room,int sink_len,float* ml_out,void* s) {
    const bool is_q8=(kq.codes!=nullptr && kq.scales!=nullptr && vq.codes!=nullptr && vq.scales!=nullptr);
    const uint16_t* k_ptr=is_q8?nullptr:k;
    const uint16_t* v_ptr=is_q8?nullptr:v;
    const int8_t* kc_ptr=is_q8?kq.codes:nullptr;
    const uint16_t* ks_ptr=is_q8?kq.scales:nullptr;
    const int8_t* vc_ptr=is_q8?vq.codes:nullptr;
    const uint16_t* vs_ptr=is_q8?vq.scales:nullptr;
    const int per=heads/kv;
    const int eff_sink=std::max(sink_len,0);
    Args a;
    a.p[0]=q;a.p[1]=k_ptr;a.p[2]=v_ptr;a.p[3]=out;a.p[4]=at;
    a.p[5]=kc_ptr;a.p[6]=ks_ptr;a.p[7]=vc_ptr;a.p[8]=vs_ptr;a.p[10]=ml_out;
    a.dim=128;a.heads=heads;a.kv=kv;a.pos=pos;a.rows=rows;a.scale=scale;
    a.window=window;a.ring=ring;a.whole=whole;a.pfx_len=eff_sink;

    int64_t keys=std::max<int64_t>(0,at?std::max<int64_t>(room,rows):(pos+rows));
    if(window>0) keys=std::min<int64_t>(keys,int64_t(window)+int64_t(eff_sink)+rows);

    const char* kname=nullptr;
    const int cores=std::max(metal_detail::hw_topo().gpu_cores,1);
    int max_splits=8;
    int64_t key_splits=1;
    size_t shared=0;
    if(rows==1) {
        kname=is_q8?"poly_attention_128_q8_g3_k4":"poly_attention_128_f16_g3_k4";
        max_splits=std::clamp((cores*8+kv-1)/kv,8,32);
        key_splits=keys>=64?(keys+127)/128:1;
        shared=(size_t(4)*size_t(per)*130u*4u+31u)/16u*16u;
    } else if(rows==2) {
        kname=is_q8?"poly_attention_128_q8_r2g3_k4":"poly_attention_128_f16_r2g3_k4";
        max_splits=std::clamp((cores*8+kv-1)/kv,8,32);
        key_splits=keys>=64?(keys+127)/128:1;
        const size_t merge_b=(size_t(4)*size_t(per)*130u*4u+31u)/16u*16u;
        const size_t sq_b=(size_t(2)*size_t(per)*128u*4u+15u)/16u*16u;
        shared=std::max(merge_b,sq_b);
    } else if(rows<=5) {
        kname=is_q8?"poly_attention_128_q8_mma16":"poly_attention_128_f16_mma16";
        max_splits=std::clamp((cores*6+kv-1)/kv,8,32);
        key_splits=keys>=64?(keys+255)/256:1;
        shared=0;
    } else {
        kname=is_q8?"poly_attention_128_q8_mma24":"poly_attention_128_f16_mma24";
        max_splits=std::clamp((cores*6+kv-1)/kv,8,32);
        key_splits=keys>=64?(keys+255)/256:1;
        shared=0;
    }

    int splits=1;
    void* scratch=nullptr;
    if(keys>=64) {
        int desired=int(std::min<int64_t>(key_splits,int64_t(max_splits)));
        desired=int(std::min<size_t>(size_t(desired),kAttnSplitFloats/(size_t(rows)*size_t(heads)*130u)));
        if(desired>1) {
            scratch=attn_split_scratch();
            if(scratch) { splits=desired;a.stride=splits;a.p[9]=scratch; }
        }
    }

    if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
        const uint64_t kv_bytes=is_q8?(uint64_t(keys)*kv*(128u+128u/16u)*2ULL):(4ULL*uint64_t(keys)*kv*128u);
        const uint64_t b=8ULL*uint64_t(rows)*heads*128u+kv_bytes;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,b,4ULL*uint64_t(rows)*heads*uint64_t(keys)*128u);
    }

    const size_t q_b=4ULL*size_t(rows)*size_t(heads)*128u;
    const size_t at_b=at?16ULL*size_t(rows):0ULL;
    const size_t scr_b=splits>1?4ULL*size_t(splits)*size_t(rows)*size_t(heads)*130u:0ULL;
    const size_t ml_b=ml_out?8ULL*size_t(rows)*size_t(heads):0ULL;
    if(splits>1) {
        const void* refs1[10]={q,k_ptr,v_ptr,nullptr,at,kc_ptr,ks_ptr,vc_ptr,vs_ptr,scratch};
        const gpu::metal::Access m1[10]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t s1[10]={q_b,0,0,0,at_b,0,0,0,0,scr_b};
        run(kname,a,s,{uint32_t(kv),1u,uint32_t(splits)},{refs1,10,true,nullptr,m1,s1},128u,shared);
        const void* refs2[11]={nullptr,nullptr,nullptr,out,nullptr,nullptr,nullptr,nullptr,nullptr,scratch,ml_out};
        const gpu::metal::Access m2[11]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t s2[11]={0,0,0,q_b,0,0,0,0,0,scr_b,ml_b};
        run("poly_attention_join",a,s,{uint32_t(heads),uint32_t(rows),1u},{refs2,11,true,nullptr,m2,s2});
    } else {
        const gpu::metal::Access m1[11]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t s1[11]={q_b,0,0,q_b,at_b,0,0,0,0,0,ml_b};
        run(kname,a,s,{uint32_t(kv),1u,1u},{a.p,11,true,nullptr,m1,s1},128u,shared);
    }
}
}
void head_norm_rope(const float* x,int stride,const float* w,float* y,int dim,int heads,int rot,float theta,
                    int64_t pos,int rows,float eps,void* s,const float* freq,const int32_t* axes,int sections,const long long* at) {
    if(dim<=0 || dim>1024 || std::abs(rot)>dim || rot%2 || sections<=0) throw std::invalid_argument("Metal head norm/rope shape");
    Args a; a.p[0]=x;a.p[1]=w;a.p[2]=y;a.p[3]=freq;a.p[4]=axes;a.p[5]=at;
    a.dim=dim;a.stride=stride;a.heads=heads;a.rot=rot;a.scale=theta;a.pos=pos;a.rows=rows;a.eps=eps;a.sections=sections;
    if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
        const uint64_t elems=uint64_t(dim)*heads*rows;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::NormElem,8ULL*elems,4ULL*elems);
    }
    const size_t n_heads=size_t(rows)*size_t(heads);
    const size_t head_stride=stride?size_t(stride):size_t(dim);
    const size_t x_b=n_heads>0?4ULL*((n_heads-1)*head_stride+size_t(dim)):0ULL;
    const size_t y_b=4ULL*n_heads*size_t(dim);
    const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[6]={x_b,4ULL*size_t(dim),y_b,0,0,at?16ULL*size_t(rows):0};
    run("poly_rope",a,s,{uint32_t(rows*heads),1,1},{a.p,6,true,nullptr,modes,sizes});
}
void head_norm_rope_rows(const float* x,int stride,const float* w,float* y,int dim,int heads,int rot,float theta,
                         int rows,float eps,void* s,int sections,const long long* turns) {
    if(dim<=0 || dim>1024 || std::abs(rot)>dim || rot%2 || sections<=0) throw std::invalid_argument("Metal head norm/rope rows shape");
    if(rows<=0) return;
    Args a; a.p[0]=x;a.p[1]=w;a.p[2]=y;a.p[5]=turns;
    a.dim=dim;a.stride=stride;a.heads=heads;a.rot=rot;a.scale=theta;a.pos=0;a.rows=rows;a.eps=eps;a.sections=sections;a.kind=1;
    if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
        const uint64_t elems=uint64_t(dim)*heads*rows;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::NormElem,8ULL*elems,4ULL*elems);
    }
    const size_t n_heads=size_t(rows)*size_t(heads);
    const size_t head_stride=stride?size_t(stride):size_t(dim);
    const size_t x_b=n_heads>0?4ULL*((n_heads-1)*head_stride+size_t(dim)):0ULL;
    const size_t y_b=4ULL*n_heads*size_t(dim);
    const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[6]={x_b,4ULL*size_t(dim),y_b,0,0,turns?16ULL*size_t(rows):0};
    run("poly_rope",a,s,{uint32_t(rows*heads),1,1},{a.p,6,true,nullptr,modes,sizes});
}
void store_f16(const float* x,uint16_t* cache,int n,int64_t pos,int rows,void* s) { store(x,cache,nullptr,n,pos,nullptr,rows,0,0,s); }
void store_f16_at(const float* x,uint16_t* cache,int n,const long long* at,int rows,int ring,void* s) { store(x,cache,nullptr,n,0,at,rows,ring,0,s); }
// The Metal kernels read a q8 cache's rows back to back (Kvq8::rs 0 or n); Qwen35 interleaves its layers on CUDA only.
void store_q8(const float* x,int8_t* codes,uint16_t* scales,int n,int64_t pos,int rows,void* s,size_t rs) {
    if(rs && rs!=size_t(n)) throw std::invalid_argument("Metal q8 cache rows are n codes apart");
    store(x,codes,scales,n,pos,nullptr,rows,0,1,s);
}
void store_q8_at(const float* x,int8_t* codes,uint16_t* scales,int n,const long long* at,int rows,int ring,void* s,size_t rs) {
    if(rs && rs!=size_t(n)) throw std::invalid_argument("Metal q8 cache rows are n codes apart");
    store(x,codes,scales,n,0,at,rows,ring,1,s);
}
// Matches declaration in engine/src/poly/qwen4_kernels.hpp under STRATA_GPU_METAL.
void store_q8_at_pfx(const float* x,int8_t* codes,uint16_t* scales,int n,const long long* at,int rows,int ring,
                     int64_t pfx_len,void* s,size_t rs) {
    if(rs && rs!=size_t(n)) throw std::invalid_argument("Metal q8 cache rows are n codes apart");
    if(pfx_len<0 || pfx_len>INT_MAX) throw std::invalid_argument("store_q8_at_pfx: invalid pfx_len");
    if(!at && pfx_len>0) throw std::logic_error("store_q8_at_pfx: null at with pfx_len > 0");
    store(x,codes,scales,n,0,at,rows,ring,1,s,int32_t(pfx_len));
}
void store_q4(const float* x,block_q4_0* out,int n,int64_t pos,int rows,void* s) {
    if(n<=0 || rows<=0) return;
    if(n%32) throw std::invalid_argument("Q4 KV rows must be a multiple of 32");
    Args a; a.p[0]=x;a.p[1]=out;a.dim=n;a.pos=pos;a.rows=rows;
    const size_t nb=size_t(n)/32;
    if(__builtin_expect(strata::poly::metal_prof_any_active(),0))
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::KvCopy,4ULL*uint64_t(n)*rows+18ULL*uint64_t(nb)*rows,0);
    const gpu::metal::Access modes[2]={gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sizes[2]={4ULL*size_t(n)*size_t(rows),0ULL};
    run("poly_store_q4",a,s,{uint32_t((nb*size_t(rows)+255)/256),1,1},{a.p,2,true,nullptr,modes,sizes},256);
}
void store_q4_at(const float* x,block_q4_0* out,int n,const long long* at,int rows,int ring,void* s) {
    if(n<=0 || rows<=0) return;
    if(n%32) throw std::invalid_argument("Q4 KV rows must be a multiple of 32");
    Args a; a.p[0]=x;a.p[1]=out;a.p[3]=at;a.dim=n;a.rows=rows;a.ring=ring;
    const size_t nb=size_t(n)/32;
    if(__builtin_expect(strata::poly::metal_prof_any_active(),0))
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::KvCopy,4ULL*uint64_t(n)*rows+18ULL*uint64_t(nb)*rows,0);
    const gpu::metal::Access modes[4]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[4]={4ULL*size_t(n)*size_t(rows),0ULL,0ULL,at?8ULL:0ULL};
    run("poly_store_q4",a,s,{uint32_t((nb*size_t(rows)+255)/256),1,1},{a.p,4,true,nullptr,modes,sizes},256);
}
void dequant_q4_to_q8(const block_q4_0* in,int8_t* codes,uint16_t* scales,int n,int rows,void* s,const long long* at) {
    if(n<=0 || rows<=0) return;
    if(n%32) throw std::invalid_argument("Q4 KV rows must be a multiple of 32");
    Args a; a.p[0]=in;a.p[1]=codes;a.p[2]=scales;a.p[3]=at;a.dim=n;a.rows=rows;
    const size_t nb=size_t(n)/32;
    if(__builtin_expect(strata::poly::metal_prof_any_active(),0))
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::KvCopy,18ULL*uint64_t(nb)*rows+uint64_t(n)*rows+2ULL*uint64_t(nb)*rows,0);
    const gpu::metal::Access modes[4]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::W,gpu::metal::Access::R};
    const size_t sizes[4]={0ULL,0ULL,0ULL,at?8ULL:0ULL};
    run("poly_dequant_q4_to_q8",a,s,{uint32_t((nb*size_t(rows)+255)/256),1,1},{a.p,4,true,nullptr,modes,sizes},256);
}
void merge_attn_piece(float* acc_out,float* acc_ml,const float* piece_out,const float* piece_ml,int rows,int heads,int dim,void* s) {
    if(rows<=0 || heads<=0 || dim<=0) return;
    Args a; a.p[0]=acc_out;a.p[1]=acc_ml;a.p[2]=piece_out;a.p[3]=piece_ml;a.dim=dim;a.heads=heads;a.rows=rows;
    const size_t row_cnt=size_t(rows)*size_t(heads);
    const gpu::metal::Access modes[4]={gpu::metal::Access::RW,gpu::metal::Access::RW,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[4]={4ULL*row_cnt*size_t(dim),8ULL*row_cnt,4ULL*row_cnt*size_t(dim),8ULL*row_cnt};
    const uint32_t th=uint32_t(std::clamp((dim+31)/32*32,32,256));
    run("poly_merge_attn_piece",a,s,{uint32_t(row_cnt),1,1},{a.p,4,true,nullptr,modes,sizes},th);
}
namespace {
struct AttnQ8MppArgs {
    const void* q = nullptr;
    const void* k_codes = nullptr;
    const void* k_scales = nullptr;
    const void* v_codes = nullptr;
    const void* v_scales = nullptr;
    const void* at = nullptr;
    void*       out = nullptr;
    void*       part_o = nullptr;
    void*       part_m = nullptr;
    void*       part_l = nullptr;
    const void* d_tree16 = nullptr;
    int64_t     pos0 = 0;
    int32_t     rows = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     window = 0;
    int32_t     ring = 0;
    int32_t     n_splits = 1;
    float       scale = 0.0f;
    int32_t     q_stride_m = 0;
};
static_assert(sizeof(AttnQ8MppArgs) == 128);

struct AttnQ8MppJoinArgs {
    const void* part_o = nullptr;
    const void* part_m = nullptr;
    const void* part_l = nullptr;
    void*       out = nullptr;
    int32_t     rows = 0;
    int32_t     n_head = 0;
    int32_t     n_splits = 1;
    int32_t     pad = 0;
};
static_assert(sizeof(AttnQ8MppJoinArgs) == 48);

struct AttnQ8MppPackQArgs {
    const void* q_in = nullptr;
    void*       q_out = nullptr;
    int32_t     rows = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     padded_m = 0;
    float       scale = 0.0f;
    int32_t     pad = 0;
};
static_assert(sizeof(AttnQ8MppPackQArgs) == 40);

std::atomic<int> g_attn_q8_mpp_override{-1};
std::atomic<int> g_flash128_gqa_dkv_override{-1};
std::atomic<bool> g_attn_q8_mpp_v3_probed{false};
std::atomic<bool> g_attn_q8_mpp_solo_v3_probed{false};
std::atomic<bool> g_attn_q8_mpp_solo_v1_probed{false};
std::atomic<bool> g_muse_attn_q8_v4_probed{false};
std::atomic<int>  g_muse_attn_q8_v4_state{-1};
MuseAttnQ8V4Pipes g_muse_attn_q8_v4_cached{};
std::mutex        g_muse_attn_q8_v4_mu;

std::atomic<bool> g_muse_attn_q8_v5_probed{false};
std::atomic<int>  g_muse_attn_q8_v5_state{-1};
MuseAttnQ8V5Pipes g_muse_attn_q8_v5_cached{};
std::mutex        g_muse_attn_q8_v5_mu;

int solo_pro_64g_q64_splits(int cores, int n_kv, int m_tot, int64_t keys, int max_splits_by_buf) noexcept {
    if (keys <= 64 || max_splits_by_buf <= 1) return 1;
    const int q_tiles_64 = std::max(1, (m_tot + 63) / 64);
    const int base_tgs = std::max(1, n_kv * q_tiles_64);
    const int target_tgs = (keys > 4096) ? std::max((cores * 18) / 5, 32)
                                         : std::max(cores * 4, 32);
    const int want_splits = std::clamp(std::max(1, target_tgs / base_tgs), 1, 40);
    const int key_splits = int(std::max<int64_t>(1, (keys + 127) / 128));
    return std::max(1, std::min({want_splits, key_splits, max_splits_by_buf}));
}

bool run_1tg_u32_layout_probe(MTL::ComputePipelineState* probe_pso, uint32_t threads) noexcept {
    if (probe_pso == nullptr) return false;
    MTL::Device* dev = gpu::metal::device();
    if (dev == nullptr) return false;
    bool probe_ok = false;
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    MTL::Buffer* buf = dev->newBuffer(sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::CommandQueue* queue = dev->newCommandQueue();
    if (buf != nullptr && queue != nullptr) {
        *static_cast<uint32_t*>(buf->contents()) = 0xDEADBEEFu;
        MTL::CommandBuffer* cb = queue->commandBuffer();
        if (cb != nullptr) {
            MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
            if (enc != nullptr) {
                enc->setComputePipelineState(probe_pso);
                enc->setBuffer(buf, 0, 0);
                enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(threads, 1, 1));
                enc->endEncoding();
                cb->commit();
                cb->waitUntilCompleted();
                const uint32_t flag = *static_cast<const uint32_t*>(buf->contents());
                probe_ok = (cb->status() == MTL::CommandBufferStatusCompleted && flag == 1u);
            }
        }
    }
    if (queue) queue->release();
    if (buf) buf->release();
    if (pool) pool->release();
    return probe_ok;
}

bool attn_q8_mpp_flag_on() noexcept {
    const int ov = g_attn_q8_mpp_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (metal_detail::metal_force_m3_enabled()) return false;
    return metal_detail::metal_tier_defaults_now().attn_q8_mpp;
}

bool flash128_gqa_dkv_enabled() noexcept {
    const int ov = g_flash128_gqa_dkv_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (metal_detail::metal_force_m3_enabled()) return false;
    return metal_detail::metal_tier_defaults_now().flash128_gqa_dkv;
}

MTL::ComputePipelineState* attn_q8_mpp_solo_v3_pipe() noexcept {
    static MTL::ComputePipelineState* const pipe = []() -> MTL::ComputePipelineState* {
        g_attn_q8_mpp_v3_probed.store(true, std::memory_order_release);
        MTL::ComputePipelineState* out = nullptr;
        try {
            std::string err;
            auto* p = metal_detail::pipeline(
                metal_detail::kMuseAttnQ8V3LibName,
                metal_detail::kMuseAttnQ8V3MslSource,
                "poly_attention_128_q8_mpp_q64_k32_16k_devq", err, /*fast_math=*/false);
            out = (p != nullptr && gpu::metal::max_threads(p) >= 128u) ? p : nullptr;
        } catch (...) {
            out = nullptr;
        }
        g_attn_q8_mpp_solo_v3_probed.store(true, std::memory_order_release);
        return out;
    }();
    return pipe;
}

MTL::ComputePipelineState* attn_q8_mpp_solo_v1_pipe() noexcept {
    static MTL::ComputePipelineState* const pipe = []() -> MTL::ComputePipelineState* {
        g_attn_q8_mpp_v3_probed.store(true, std::memory_order_release);
        MTL::ComputePipelineState* out = nullptr;
        try {
            std::string err;
            auto* p = metal_detail::pipeline(
                metal_detail::kMuseAttnQ8V3LibName,
                metal_detail::kMuseAttnQ8V3MslSource,
                "poly_attention_128_q8_mpp_q64_k64_devq_pv", err, /*fast_math=*/false);
            out = (p != nullptr && gpu::metal::max_threads(p) >= 128u) ? p : nullptr;
        } catch (...) {
            out = nullptr;
        }
        g_attn_q8_mpp_solo_v1_probed.store(true, std::memory_order_release);
        return out;
    }();
    return pipe;
}

struct AttnQ8MppPipelines {
    MTL::ComputePipelineState* q16_k32 = nullptr;
    MTL::ComputePipelineState* q32_k32 = nullptr;
    MTL::ComputePipelineState* q64_k64_devq = nullptr;
    MTL::ComputePipelineState* pack_q = nullptr;
    MTL::ComputePipelineState* join = nullptr;
    bool ready = false;
};

const AttnQ8MppPipelines& attn_q8_mpp_pipelines() noexcept {
    static const AttnQ8MppPipelines pipes = [] {
        AttnQ8MppPipelines out;
        try {
            auto get = [](const char* fn, uint32_t min_th) -> MTL::ComputePipelineState* {
                std::string err;
                auto* p = metal_detail::pipeline(
                    metal_detail::kAttnQ8MppLibName,
                    metal_detail::kAttnQ8MppMslSource,
                    fn, err, /*fast_math=*/false);
                return (p != nullptr && gpu::metal::max_threads(p) >= min_th) ? p : nullptr;
            };
            out.q16_k32      = get("poly_attention_128_q8_mpp_q16_k32", 128u);
            out.q32_k32      = get("poly_attention_128_q8_mpp_q32_k32", 128u);
            out.q64_k64_devq = get("poly_attention_128_q8_mpp_q64_k64_devq", 128u);
            out.pack_q       = get("poly_attention_128_q8_mpp_pack_q", 128u);
            out.join         = get("poly_attention_128_q8_mpp_join", 32u);
            out.ready = out.q16_k32 && out.q32_k32 && out.q64_k64_devq && out.pack_q && out.join;
        } catch (...) {
            out = {};
        }
        return out;
    }();
    return pipes;
}

// Per-stream persistent scratch buffers allocated lazily on first enabled call (retained for
// process lifetime so recorded Metal graphs keep valid device pointers across replays, and
// isolated per stream so concurrent Metal streams / Engine instances never race).
constexpr size_t kAttnQ8MppPartBytes  = size_t(12) << 20;  // 12 MiB: covers splits<=40 at rows=16, heads=32
constexpr size_t kAttnQ8MppQPackBytes = size_t(512) << 10; // 512 KiB: covers up to kv*padded_m <= 2048

struct AttnQ8MppScratch {
    struct StreamSlot {
        void* part = nullptr;
        bool  part_tried = false;
        void* qpack = nullptr;
        bool  qpack_tried = false;
    };

    // Lock-free fast path for the primary (first allocated) stream: once fast_stream_set is
    // published under `mu`, `fast_stream` is immutable and `fast_part`/`fast_qpack` transition
    // at most once from nullptr to a permanent buffer pointer (0 extra bytes on single-stream runs).
    std::atomic<void*> fast_stream{nullptr};
    std::atomic<bool>  fast_stream_set{false};
    std::atomic<void*> fast_part{nullptr};
    std::atomic<void*> fast_qpack{nullptr};

    std::mutex mu;
    std::unordered_map<void*, StreamSlot> slots;

    ~AttnQ8MppScratch() {
        bool any = false;
        for (const auto& kv : slots) {
            if (kv.second.part || kv.second.qpack) {
                any = true;
                break;
            }
        }
        if (any) {
            gpu::device_synchronize();
            for (const auto& kv : slots) {
                if (kv.second.part) gpu::free_device(kv.second.part);
                if (kv.second.qpack) gpu::free_device(kv.second.qpack);
            }
        }
    }

    void publish_fast_locked(void* stream, void* ptr, bool is_qpack) noexcept {
        if (!ptr) return;
        if (!fast_stream_set.load(std::memory_order_relaxed)) {
            fast_stream.store(stream, std::memory_order_relaxed);
            if (is_qpack) fast_qpack.store(ptr, std::memory_order_relaxed);
            else          fast_part.store(ptr, std::memory_order_relaxed);
            fast_stream_set.store(true, std::memory_order_release);
        } else if (fast_stream.load(std::memory_order_relaxed) == stream) {
            if (is_qpack) fast_qpack.store(ptr, std::memory_order_release);
            else          fast_part.store(ptr, std::memory_order_release);
        }
    }

    bool ensure(void* stream, bool need_part, bool need_qpack,
                void*& out_part, void*& out_qpack) noexcept {
        out_part = nullptr;
        out_qpack = nullptr;
        if (!need_part && !need_qpack) return true;
        if (fast_stream_set.load(std::memory_order_acquire) &&
            fast_stream.load(std::memory_order_relaxed) == stream) {
            void* p = need_part ? fast_part.load(std::memory_order_acquire) : nullptr;
            void* q = need_qpack ? fast_qpack.load(std::memory_order_acquire) : nullptr;
            if ((!need_part || p != nullptr) && (!need_qpack || q != nullptr)) {
                out_part = p;
                out_qpack = q;
                return true;
            }
        }
        try {
            std::lock_guard<std::mutex> lk(mu);
            StreamSlot& sl = slots[stream];
            if (need_part && !sl.part_tried) {
                sl.part_tried = true;
                if (gpu::malloc_device_raw(&sl.part, kAttnQ8MppPartBytes) != gpu::kSuccess) {
                    (void) gpu::get_last_error();
                    sl.part = nullptr;
                }
                if (sl.part) publish_fast_locked(stream, sl.part, /*is_qpack=*/false);
            }
            if (need_qpack && !sl.qpack_tried) {
                sl.qpack_tried = true;
                if (gpu::malloc_device_raw(&sl.qpack, kAttnQ8MppQPackBytes) != gpu::kSuccess) {
                    (void) gpu::get_last_error();
                    sl.qpack = nullptr;
                }
                if (sl.qpack) publish_fast_locked(stream, sl.qpack, /*is_qpack=*/true);
            }
            if ((need_part && !sl.part) || (need_qpack && !sl.qpack)) return false;
            out_part = need_part ? sl.part : nullptr;
            out_qpack = need_qpack ? sl.qpack : nullptr;
            return true;
        } catch (...) {
            return false;
        }
    }
};

AttnQ8MppScratch& attn_q8_mpp_scratch() noexcept {
    static AttnQ8MppScratch sc;
    return sc;
}
}  // namespace

bool attn_q8_mpp_v3_pipelines_probed() noexcept {
    return g_attn_q8_mpp_v3_probed.load(std::memory_order_acquire);
}

bool muse_attn_q8_v4_pipelines_probed() noexcept {
    return g_muse_attn_q8_v4_probed.load(std::memory_order_acquire);
}

bool muse_attn_q8_v5_pipelines_probed() noexcept {
    return g_muse_attn_q8_v5_probed.load(std::memory_order_acquire);
}

MuseAttnQ8V5Pipes muse_attn_q8_v5_pipes(bool allow_probe) noexcept {
    if (metal_detail::metal_force_m3_enabled() ||
        !metal_detail::is_apple10_gen17(metal_detail::hw_topo()) ||
        !gpu::metal::optimize() ||
        !metal_detail::mm_backend_is_m4()) {
        return {};
    }
    const int cached = g_muse_attn_q8_v5_state.load(std::memory_order_acquire);
    if (__builtin_expect(cached >= 0, 1)) {
        return (cached == 1) ? g_muse_attn_q8_v5_cached : MuseAttnQ8V5Pipes{};
    }
    if (!allow_probe) {
        return {};
    }
    try {
        if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
            return {};
        }
    } catch (...) {
        return {};
    }

    std::lock_guard<std::mutex> lk(g_muse_attn_q8_v5_mu);
    const int again = g_muse_attn_q8_v5_state.load(std::memory_order_acquire);
    if (again >= 0) {
        return (again == 1) ? g_muse_attn_q8_v5_cached : MuseAttnQ8V5Pipes{};
    }
    g_muse_attn_q8_v5_probed.store(true, std::memory_order_release);

    MuseAttnQ8V5Pipes out{};
    try {
        auto compile_v5 = [](const char* fn, uint32_t min_th) -> MTL::ComputePipelineState* {
            std::string err;
            auto* p = metal_detail::pipeline(
                metal_detail::kMuseAttnQ8V5LibName,
                metal_detail::kMuseAttnQ8V5MslSource,
                fn, err, /*fast_math=*/false);
            return (p != nullptr && gpu::metal::max_threads(p) >= min_th) ? p : nullptr;
        };

        auto* probe_pso = compile_v5("muse_attn_q8_v5_layout_probe", 128u);
        if (run_1tg_u32_layout_probe(probe_pso, 128u)) {
            out.solo_64  = compile_v5("poly_attention_128_q8_v5_64x32_regcp",  128u);
            out.solo_128 = compile_v5("poly_attention_128_q8_v5_128x32_regcp", 256u);
            out.cow_64   = compile_v5("muse_cow_pfx_q8_v5_64x32_regcp",        128u);
            out.cow_128  = compile_v5("muse_cow_pfx_q8_v5_128x32_regcp",       256u);
            out.batch_64 = compile_v5("muse_batch_attn_q8_v5_64x32_regcp",     128u);
            out.ready = (out.solo_64 != nullptr && out.solo_128 != nullptr &&
                         out.cow_64 != nullptr && out.cow_128 != nullptr &&
                         out.batch_64 != nullptr);
        }
    } catch (...) {
        out = {};
    }

    if (out.ready) {
        g_muse_attn_q8_v5_cached = out;
        g_muse_attn_q8_v5_state.store(1, std::memory_order_release);
        return out;
    }
    g_muse_attn_q8_v5_cached = {};
    g_muse_attn_q8_v5_state.store(0, std::memory_order_release);
    return {};
}

MuseAttnQ8V4Pipes muse_attn_q8_v4_pipes(bool allow_probe) noexcept {
    if (metal_detail::metal_force_m3_enabled() ||
        !metal_detail::is_apple10_gen17(metal_detail::hw_topo()) ||
        !gpu::metal::optimize() ||
        !metal_detail::mm_backend_is_m4()) {
        return {};
    }
    const int cached = g_muse_attn_q8_v4_state.load(std::memory_order_acquire);
    if (__builtin_expect(cached >= 0, 1)) {
        return (cached == 1) ? g_muse_attn_q8_v4_cached : MuseAttnQ8V4Pipes{};
    }
    if (!allow_probe) {
        return {};
    }
    try {
        if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
            return {};
        }
    } catch (...) {
        return {};
    }

    std::lock_guard<std::mutex> lk(g_muse_attn_q8_v4_mu);
    const int again = g_muse_attn_q8_v4_state.load(std::memory_order_acquire);
    if (again >= 0) {
        return (again == 1) ? g_muse_attn_q8_v4_cached : MuseAttnQ8V4Pipes{};
    }
    g_muse_attn_q8_v4_probed.store(true, std::memory_order_release);

    MuseAttnQ8V4Pipes out{};
    try {
        auto compile_v4 = [](const char* fn, uint32_t min_th) -> MTL::ComputePipelineState* {
            std::string err;
            auto* p = metal_detail::pipeline(
                metal_detail::kMuseAttnQ8V4LibName,
                metal_detail::kMuseAttnQ8V4MslSource,
                fn, err, /*fast_math=*/false);
            return (p != nullptr && gpu::metal::max_threads(p) >= min_th) ? p : nullptr;
        };

        auto* probe_pso = compile_v4("muse_attn_q8_v4_layout_probe", 128u);
        if (run_1tg_u32_layout_probe(probe_pso, 128u)) {
            out.cow   = compile_v4("muse_cow_pfx_q8_v4_regsm_devq", 128u);
            out.batch = compile_v4("muse_batch_attn_q8_v4_regsm_devq", 128u);
            out.solo  = compile_v4("poly_attention_128_q8_v4_regsm_devq", 128u);
            out.ready = (out.cow != nullptr && out.batch != nullptr && out.solo != nullptr);
        }
    } catch (...) {
        out = {};
    }

    if (out.ready) {
        g_muse_attn_q8_v4_cached = out;
        g_muse_attn_q8_v4_state.store(1, std::memory_order_release);
        return out;
    }
    g_muse_attn_q8_v4_cached = {};
    g_muse_attn_q8_v4_state.store(0, std::memory_order_release);
    return {};
}

SoloAttnQ8DevqPlan plan_solo_attn_q8_devq(const metal_detail::MetalHwTopo& topo,
                                          bool autotune, bool force_m3,
                                          int n_kv, int m_tot, int gqa,
                                          int64_t keys, int max_splits_by_buf) noexcept {
    SoloAttnQ8DevqPlan out{};
    const int q_tiles_64 = std::max(1, (m_tot + 63) / 64);
    const int base_tgs_64 = std::max(1, n_kv * q_tiles_64);
    const int cores = std::max(topo.gpu_cores, 1);

    const bool tier_ok = autotune && !force_m3 && (gqa == 16);
    const bool pro_64g = tier_ok &&
                         metal_detail::is_apple10_pro_64g_tier(topo) &&
                         !metal_detail::is_apple10_ultra_96g_tier(topo);
    const bool ultra_96g = tier_ok && metal_detail::is_apple10_ultra_96g_tier(topo);

    if (pro_64g) {
        if (m_tot >= 128 && ((m_tot % 128) == 0 || m_tot >= 256)) {
            out.kernel = SoloAttnQ8DevqKernel::V5_128x32_RegCp;
            out.q_tile = 128;
            out.threads = 256;
            const int base_tgs_128 = std::max(1, n_kv * std::max(1, (m_tot + 127) / 128));
            if (keys > 64 && max_splits_by_buf > 1) {
                const int target_tgs = (keys > 4096)
                                           ? ((base_tgs_128 <= 2) ? std::max(cores * 4, 32)
                                                                  : std::max(cores * 2, 32))
                                           : std::max(cores * 4, 32);
                const int want_splits = std::clamp(std::max(1, target_tgs / base_tgs_128), 1, 40);
                const int key_splits = int(std::max<int64_t>(1, (keys + 127) / 128));
                out.splits = std::max(1, std::min({want_splits, key_splits, max_splits_by_buf}));
            }
            return out;
        }
        out.kernel = SoloAttnQ8DevqKernel::V5_64x32_RegCp;
        out.q_tile = 64;
        out.threads = 128;
        out.splits = solo_pro_64g_q64_splits(cores, n_kv, m_tot, keys, max_splits_by_buf);
        return out;
    }

    if (ultra_96g) {
        out.kernel = SoloAttnQ8DevqKernel::V4_64x32_RegSm;
        out.q_tile = 64;
        out.threads = 128;
        if (keys > 64 && max_splits_by_buf > 1) {
            // Verified Apple10 Ultra 96G+ (64c): V4_64x32_RegSm targeting 3 full waves (cores * 3 == 192 TGs on 64c)
            // with floor division clamped to [1, 32] (avoids 4th-wave cliff & excess split-K overhead):
            // R=12 (base=6) -> 32 (192 TGs); R=16 (base=8) -> 24 (192 TGs); R=8 (base=4) -> 32 (128 TGs).
            const int target_tgs = std::max(cores * 3, 32);
            const int want_splits = std::clamp(std::max(1, target_tgs / base_tgs_64), 1, 32);
            const int key_splits = int(std::max<int64_t>(1, (keys + 127) / 128));
            out.splits = std::max(1, std::min({want_splits, key_splits, max_splits_by_buf}));
        }
        return out;
    }

    // Unmeasured tiers, GQA != 16, AUTOTUNE=0, or FORCE_M3=1: byte-identical to baseline.
    out.kernel = SoloAttnQ8DevqKernel::Baseline_64x64;
    out.q_tile = 64;
    out.threads = 128;
    if (keys > 64 && max_splits_by_buf > 1) {
        const int target_tgs = std::max(cores * 4, 32);
        const int want_splits = std::clamp((target_tgs + base_tgs_64 - 1) / base_tgs_64, 1, 40);
        const int key_splits = int(std::max<int64_t>(1, (keys + 127) / 128));
        out.splits = std::max(1, std::min({want_splits, key_splits, max_splits_by_buf}));
    }
    return out;
}

bool metal_attn_q8_mpp_flag_on() noexcept {
    return attn_q8_mpp_flag_on();
}

bool metal_flash128_gqa_dkv_flag_on() noexcept {
    return flash128_gqa_dkv_enabled();
}

bool metal_attn_q8_mpp_enabled() noexcept {
    if (!attn_q8_mpp_flag_on()) return false;
    if (metal_detail::metal_force_m3_enabled() ||
        !metal_detail::hw_topo().is_apple10 || !gpu::metal::optimize()) {
        return false;
    }
    return attn_q8_mpp_pipelines().ready;
}

void metal_attn_q8_mpp_set_override(int mode) noexcept {
    g_attn_q8_mpp_override.store(mode, std::memory_order_relaxed);
}

bool try_attend_128_q8_mpp(const float* q, int64_t pos, int rows, float* out,
                           int dim, int heads, int kv, float scale, void* stream,
                           int window, int ring, bool whole, const long long* at, int room,
                           Kvq8 kq, Kvq8 vq, const float* sinks, float* ml_out,
                           const void* d_tree16) {
    if (!metal_attn_q8_mpp_enabled()) return false;
    if (dim != 128 || !kq.codes || !kq.scales || !vq.codes || !vq.scales ||
        ml_out != nullptr || sinks != nullptr || whole ||
        (d_tree16 != nullptr && (uintptr_t(d_tree16) & 15ULL) != 0ULL) ||
        rows < 1 || rows > 16 || kv <= 0 || heads <= 0 || (heads % kv) != 0) {
        return false;
    }
    if ((kq.rs && kq.rs != size_t(kv) * 128u) || (vq.rs && vq.rs != size_t(kv) * 128u)) {
        return false;
    }
    const int per = heads / kv;
    if (per < 4 || per > 32) return false;

    const auto& pipes = attn_q8_mpp_pipelines();
    if (!pipes.ready) return false;

    int64_t keys = at ? std::max<int64_t>(int64_t(room) / 2, int64_t(rows)) : (pos + int64_t(rows));
    if (window > 0) keys = std::min<int64_t>(keys, int64_t(window) + int64_t(rows));
    if (keys < 0) keys = 0;

    const auto& topo = metal_detail::hw_topo();
    const bool autotune = metal_detail::metal_autotune_enabled();
    const bool force_m3 = metal_detail::metal_force_m3_enabled();
    const bool allow_probe = !gpu::stream_capturing(static_cast<gpu::Stream>(stream));
    const bool pro_64g_eligible = autotune && !force_m3 && (per == 16) &&
                                  metal_detail::is_apple10_pro_64g_tier(topo) &&
                                  !metal_detail::is_apple10_ultra_96g_tier(topo);
    const int64_t swa_keys =
        (window > 0 && at != nullptr)
            ? std::min<int64_t>(int64_t(room), int64_t(window) + int64_t(rows))
            : keys;

    const int m_tot = rows * per;
    const int cores = std::max(topo.gpu_cores, 1);
    const int target_tgs = std::max(cores * 4, 32);

    constexpr size_t kUsablePartBytes = kAttnQ8MppPartBytes - 1024u;
    const size_t bytes_per_split = size_t(rows) * size_t(heads) * 130u * sizeof(float);
    const int max_splits_by_buf = int(kUsablePartBytes / std::max<size_t>(1u, bytes_per_split));

    bool use_devq = false;
    int q_tile = 32;
    uint32_t attn_threads = 128u;
    int min_keys_per_split = 64;
    int padded_m = 0;
    MTL::ComputePipelineState* p_attn = pipes.q32_k32;
    int splits = 1;

    const auto qpack_fits = [&](int cand_m) noexcept -> bool {
        return size_t(kv) * size_t(cand_m) * 128u * 2u <= kAttnQ8MppQPackBytes;
    };
    const int padded_64  = ((m_tot + 63) / 64) * 64;
    const int padded_128 = ((m_tot + 127) / 128) * 128;

    const auto resolve_pro_devq = [&](const SoloAttnQ8DevqPlan& plan, int64_t devq_keys,
                                      bool allow_v3_fallback) -> bool {
        if (!qpack_fits(padded_64)) return false;
        if (plan.kernel == SoloAttnQ8DevqKernel::V5_128x32_RegCp) {
            const auto v5 = muse_attn_q8_v5_pipes(allow_probe);
            if (v5.ready && v5.solo_128 != nullptr && qpack_fits(padded_128)) {
                use_devq = true;
                p_attn = v5.solo_128;
                q_tile = 128;
                padded_m = padded_128;
                attn_threads = 256u;
                min_keys_per_split = 128;
                splits = plan.splits;
                return true;
            }
            // Fail-closed cleanly to 64x32 (V5_64x32 -> V4 -> V3) with q_tile=64, threads=128, and q64 splits.
            MTL::ComputePipelineState* fb = (v5.ready && v5.solo_64 != nullptr) ? v5.solo_64 : nullptr;
            if (fb == nullptr) {
                const auto v4 = muse_attn_q8_v4_pipes(allow_probe);
                fb = (v4.ready && v4.solo != nullptr) ? v4.solo : nullptr;
            }
            if (fb == nullptr && allow_v3_fallback &&
                (allow_probe || g_attn_q8_mpp_solo_v3_probed.load(std::memory_order_acquire))) {
                fb = attn_q8_mpp_solo_v3_pipe();
            }
            if (fb != nullptr) {
                use_devq = true;
                p_attn = fb;
                q_tile = 64;
                padded_m = padded_64;
                attn_threads = 128u;
                min_keys_per_split = 128;
                splits = solo_pro_64g_q64_splits(cores, kv, m_tot, devq_keys, max_splits_by_buf);
                return true;
            }
            return false;
        }
        if (plan.kernel == SoloAttnQ8DevqKernel::V5_64x32_RegCp) {
            const auto v5 = muse_attn_q8_v5_pipes(allow_probe);
            MTL::ComputePipelineState* alt = (v5.ready && v5.solo_64 != nullptr) ? v5.solo_64 : nullptr;
            if (alt == nullptr) {
                const auto v4 = muse_attn_q8_v4_pipes(allow_probe);
                alt = (v4.ready && v4.solo != nullptr) ? v4.solo : nullptr;
            }
            if (alt == nullptr && allow_v3_fallback &&
                (allow_probe || g_attn_q8_mpp_solo_v3_probed.load(std::memory_order_acquire))) {
                alt = attn_q8_mpp_solo_v3_pipe();
            }
            if (alt != nullptr) {
                use_devq = true;
                p_attn = alt;
                q_tile = 64;
                padded_m = padded_64;
                attn_threads = 128u;
                min_keys_per_split = 128;
                splits = plan.splits;
                return true;
            }
            return false;
        }
        return false;
    };

    if (rows == 1 && per <= 16) {
        p_attn = pipes.q16_k32;
        q_tile = 16;
        min_keys_per_split = 64;
    } else if (rows >= 2 && keys > 4096) {
        if (qpack_fits(padded_64)) {
            const SoloAttnQ8DevqPlan devq_plan = plan_solo_attn_q8_devq(
                topo, autotune, force_m3, kv, m_tot, per, keys, max_splits_by_buf);
            if (!resolve_pro_devq(devq_plan, keys, /*allow_v3_fallback=*/true)) {
                use_devq = true;
                padded_m = padded_64;
                p_attn = pipes.q64_k64_devq;
                q_tile = 64;
                attn_threads = 128u;
                min_keys_per_split = 128;
                MTL::ComputePipelineState* alt = nullptr;
                if (devq_plan.kernel == SoloAttnQ8DevqKernel::V4_64x32_RegSm) {
                    const auto v4 = muse_attn_q8_v4_pipes(allow_probe);
                    alt = (v4.ready && v4.solo != nullptr) ? v4.solo : nullptr;
                    if (alt == nullptr &&
                        (allow_probe || g_attn_q8_mpp_solo_v3_probed.load(std::memory_order_acquire))) {
                        alt = attn_q8_mpp_solo_v3_pipe();
                    }
                } else if (devq_plan.kernel == SoloAttnQ8DevqKernel::V3_64x32_16k) {
                    if (allow_probe || g_attn_q8_mpp_solo_v3_probed.load(std::memory_order_acquire)) {
                        alt = attn_q8_mpp_solo_v3_pipe();
                    }
                } else if (devq_plan.kernel == SoloAttnQ8DevqKernel::V1_64x64_PrefetchV) {
                    if (allow_probe || g_attn_q8_mpp_solo_v1_probed.load(std::memory_order_acquire)) {
                        alt = attn_q8_mpp_solo_v1_pipe();
                    }
                }
                if (alt != nullptr) {
                    p_attn = alt;
                    splits = devq_plan.splits;
                } else if (devq_plan.kernel == SoloAttnQ8DevqKernel::Baseline_64x64) {
                    splits = devq_plan.splits;
                } else {
                    // Fallback cleanly to baseline splits if companion pipeline failed to compile or capture blocked probe.
                    splits = plan_solo_attn_q8_devq(
                                 topo, /*autotune=*/false, force_m3, kv, m_tot, per, keys, max_splits_by_buf)
                                 .splits;
                }
            }
        }
    } else if (pro_64g_eligible && rows >= 4 && m_tot >= 64 && swa_keys >= 1536) {
        const SoloAttnQ8DevqPlan devq_plan = plan_solo_attn_q8_devq(
            topo, autotune, force_m3, kv, m_tot, per, swa_keys, max_splits_by_buf);
        (void) resolve_pro_devq(devq_plan, swa_keys, /*allow_v3_fallback=*/false);
    }

    const int q_tiles_per_kv = (m_tot + q_tile - 1) / q_tile;
    if (!use_devq && keys > 64 && max_splits_by_buf > 1) {
        const int base_tgs = std::max(1, kv * q_tiles_per_kv);
        const int want_splits = std::clamp((target_tgs + base_tgs - 1) / base_tgs, 1, 40);
        const int key_splits = int(std::max<int64_t>(1, (keys + min_keys_per_split - 1) / min_keys_per_split));
        splits = std::min({want_splits, key_splits, max_splits_by_buf});
        splits = std::max(1, splits);
    }

    size_t pm_off = 0;
    size_t pl_off = 0;
    size_t part_total_b = 0;
    if (splits > 1) {
        const size_t n_slots = size_t(rows) * size_t(heads) * size_t(splits);
        const size_t po_b = n_slots * 128u * sizeof(float);
        const size_t pm_b = n_slots * sizeof(float);
        const size_t pl_b = n_slots * sizeof(float);
        pm_off = (po_b + 255u) & ~size_t(255u);
        pl_off = (pm_off + pm_b + 255u) & ~size_t(255u);
        part_total_b = pl_off + pl_b;
        if (part_total_b > kAttnQ8MppPartBytes) return false;
    }

    void* base_part = nullptr;
    void* qpack_ptr = nullptr;
    if (!attn_q8_mpp_scratch().ensure(stream, splits > 1, use_devq, base_part, qpack_ptr)) {
        return false;
    }

    void* part_o = nullptr;
    void* part_m = nullptr;
    void* part_l = nullptr;
    if (splits > 1) {
        auto* pbytes = static_cast<uint8_t*>(base_part);
        part_o = pbytes;
        part_m = pbytes + pm_off;
        part_l = pbytes + pl_off;
    }

    const bool prof_on = __builtin_expect(strata::poly::metal_prof_any_active(), 0);
    const size_t q_b = 4ULL * size_t(rows) * size_t(heads) * 128ULL;
    const size_t at_b = at ? 8ULL : 0ULL;
    auto st = static_cast<gpu::Stream>(stream);

    const void* q_arg = q;
    size_t q_in_b = q_b;
    if (use_devq) {
        const size_t qp_b = 2ULL * size_t(kv) * size_t(padded_m) * 128ULL;
        AttnQ8MppPackQArgs pa;
        pa.q_in = q;
        pa.q_out = qpack_ptr;
        pa.rows = rows;
        pa.n_head = heads;
        pa.n_kv = kv;
        pa.padded_m = padded_m;
        pa.scale = scale;
        if (prof_on) strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, 0, 0);
        const void* refs_p[2] = {pa.q_in, pa.q_out};
        const gpu::metal::Access modes_p[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes_p[2] = {q_b, qp_b};
        const uint32_t pack_tgs = uint32_t((size_t(kv) * size_t(padded_m) + 3u) / 4u);
        auto rc = gpu::metal::dispatch(st, pipes.pack_q, &pa, sizeof(pa), {pack_tgs, 1u, 1u}, {128u, 1u, 1u},
                                       0, {refs_p, 2, true, nullptr, modes_p, sizes_p});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
        q_arg = qpack_ptr;
        q_in_b = qp_b;
    }

    AttnQ8MppArgs aa;
    aa.q = q_arg;
    aa.k_codes = kq.codes;
    aa.k_scales = kq.scales;
    aa.v_codes = vq.codes;
    aa.v_scales = vq.scales;
    aa.at = at;
    aa.out = out;
    aa.part_o = part_o;
    aa.part_m = part_m;
    aa.part_l = part_l;
    aa.d_tree16 = d_tree16;
    aa.pos0 = pos;
    aa.rows = rows;
    aa.n_head = heads;
    aa.n_kv = kv;
    aa.window = window;
    aa.ring = ring;
    aa.n_splits = splits;
    aa.scale = scale;
    aa.q_stride_m = padded_m;

    if (prof_on) {
        const uint64_t kv_bytes = uint64_t(keys) * uint64_t(kv) * (128ULL + 128ULL / 16ULL) * 2ULL;
        const uint64_t b = 8ULL * uint64_t(rows) * uint64_t(heads) * 128ULL + kv_bytes;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, b,
                                      4ULL * uint64_t(rows) * uint64_t(heads) * uint64_t(keys) * 128ULL);
    }

    if (splits > 1) {
        const void* refs_a[8] = {aa.q, aa.k_codes, aa.k_scales, aa.v_codes, aa.v_scales, aa.at, base_part, d_tree16};
        const gpu::metal::Access modes_a[8] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes_a[8] = {q_in_b, 0, 0, 0, 0, at_b, part_total_b, 448u};
        const size_t n_refs_a = d_tree16 ? 8u : 7u;
        auto rc = gpu::metal::dispatch(st, p_attn, &aa, sizeof(aa),
                                       {uint32_t(q_tiles_per_kv), uint32_t(splits), uint32_t(kv)},
                                       {attn_threads, 1u, 1u}, 0, {refs_a, n_refs_a, true, nullptr, modes_a, sizes_a});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));

        AttnQ8MppJoinArgs ja;
        ja.part_o = part_o;
        ja.part_m = part_m;
        ja.part_l = part_l;
        ja.out = out;
        ja.rows = rows;
        ja.n_head = heads;
        ja.n_splits = splits;
        if (prof_on) strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, 0, 0);
        const void* refs_j[2] = {base_part, out};
        const gpu::metal::Access modes_j[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes_j[2] = {part_total_b, q_b};
        rc = gpu::metal::dispatch(st, pipes.join, &ja, sizeof(ja),
                                  {uint32_t(heads), uint32_t(rows), 1u},
                                  {32u, 1u, 1u}, 0, {refs_j, 2, true, nullptr, modes_j, sizes_j});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    } else {
        const void* refs_a[8] = {aa.q, aa.k_codes, aa.k_scales, aa.v_codes, aa.v_scales, aa.at, out, d_tree16};
        const gpu::metal::Access modes_a[8] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes_a[8] = {q_in_b, 0, 0, 0, 0, at_b, q_b, 448u};
        const size_t n_refs_a = d_tree16 ? 8u : 7u;
        auto rc = gpu::metal::dispatch(st, p_attn, &aa, sizeof(aa),
                                       {uint32_t(q_tiles_per_kv), 1u, uint32_t(kv)},
                                       {attn_threads, 1u, 1u}, 0, {refs_a, n_refs_a, true, nullptr, modes_a, sizes_a});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    }
    return true;
}

namespace {
struct AttnNvfp4MppArgs {
    const void* q = nullptr;
    const void* k_nvfp4 = nullptr;
    const void* v_nvfp4 = nullptr;
    const void* at = nullptr;
    void*       out = nullptr;
    void*       part_o = nullptr;
    void*       part_m = nullptr;
    void*       part_l = nullptr;
    const void* d_tree16 = nullptr;
    int64_t     pos0 = 0;
    int32_t     rows = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     n_splits = 1;
    float       scale = 0.0f;
    int32_t     q_stride_m = 0;
    int32_t     pad0 = 0;
    int32_t     pad1 = 0;
};
static_assert(sizeof(AttnNvfp4MppArgs) == 112);

std::atomic<int> g_attn_nvfp4_mpp_override{-1};

bool attn_nvfp4_mpp_flag_on() noexcept {
    const int ov = g_attn_nvfp4_mpp_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = strata::poly::env::env_tri("STRATA_METAL_ATTN_NVFP4_MPP");
    if (env >= 0) return env != 0;
    return metal_detail::metal_autotune_enabled() && metal_detail::hw_topo().is_apple10;
}

struct AttnNvfp4MppPipelines {
    MTL::ComputePipelineState* q16_k32 = nullptr;
    MTL::ComputePipelineState* q32_k32 = nullptr;
    MTL::ComputePipelineState* q64_k32_devq = nullptr;
    MTL::ComputePipelineState* pack_q = nullptr;
    MTL::ComputePipelineState* join = nullptr;
    bool ready = false;
};

const AttnNvfp4MppPipelines& attn_nvfp4_mpp_pipelines() noexcept {
    static const AttnNvfp4MppPipelines pipes = [] {
        AttnNvfp4MppPipelines out;
        try {
            auto get = [](const char* fn, uint32_t min_th) -> MTL::ComputePipelineState* {
                std::string err;
                auto* p = metal_detail::pipeline(
                    metal_detail::kAttnNvfp4MppLibName,
                    metal_detail::kAttnNvfp4MppMslSource,
                    fn, err, /*fast_math=*/false);
                return (p != nullptr && gpu::metal::max_threads(p) >= min_th) ? p : nullptr;
            };
            out.q16_k32      = get("poly_attention_128_nvfp4_mpp_q16_k32", 128u);
            out.q32_k32      = get("poly_attention_128_nvfp4_mpp_q32_k32", 128u);
            out.q64_k32_devq = get("poly_attention_128_nvfp4_mpp_q64_k32_devq", 128u);
            out.pack_q       = get("poly_attention_128_nvfp4_mpp_pack_q", 128u);
            out.join         = get("poly_attention_128_nvfp4_mpp_join", 32u);
            out.ready = out.q16_k32 && out.q32_k32 && out.q64_k32_devq && out.pack_q && out.join;
        } catch (...) {
            out = {};
        }
        return out;
    }();
    return pipes;
}
}  // namespace

bool metal_attn_nvfp4_mpp_enabled() noexcept {
    if (!attn_nvfp4_mpp_flag_on()) return false;
    if (metal_detail::metal_force_m3_enabled() ||
        !metal_detail::hw_topo().is_apple10 || !gpu::metal::optimize()) {
        return false;
    }
    return attn_nvfp4_mpp_pipelines().ready;
}

void metal_attn_nvfp4_mpp_set_override(int mode) noexcept {
    g_attn_nvfp4_mpp_override.store(mode, std::memory_order_relaxed);
}

bool try_attend_128_nvfp4_mpp(const float* q, int64_t pos, int rows, float* out,
                              int dim, int heads, int kv, float scale, void* stream,
                              const long long* at, int room,
                              const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                              const void* d_tree16) {
    if (!metal_attn_nvfp4_mpp_enabled()) return false;
    if (dim != 128 || !q || !out || !k_nvfp4 || !v_nvfp4 ||
        ((uintptr_t(k_nvfp4) | uintptr_t(v_nvfp4)) & 7ULL) != 0ULL ||
        ((uintptr_t(q) | uintptr_t(out)) & 15ULL) != 0ULL ||
        (at != nullptr && (uintptr_t(at) & 7ULL) != 0ULL) ||
        (d_tree16 != nullptr && (uintptr_t(d_tree16) & 15ULL) != 0ULL) ||
        rows < 1 || rows > 16 || kv <= 0 || heads <= 0 || (heads % kv) != 0 ||
        (at != nullptr && room < 1)) {
        return false;
    }
    const int per = heads / kv;
    if (per < 4 || per > 32) return false;

    const auto& pipes = attn_nvfp4_mpp_pipelines();
    if (!pipes.ready) return false;

    int64_t keys = at ? std::max<int64_t>(int64_t(room) / 2, int64_t(rows)) : (pos + int64_t(rows));
    if (keys < 0) keys = 0;

    const int m_tot = rows * per;
    bool use_devq = false;
    int q_tile = 32;
    int min_keys_per_split = 64;
    int padded_m = 0;
    MTL::ComputePipelineState* p_attn = pipes.q32_k32;

    if (rows == 1 && per <= 16) {
        p_attn = pipes.q16_k32;
        q_tile = 16;
        min_keys_per_split = 64;
    } else if (rows >= 2 && keys > 2048) {
        const int cand_padded = ((m_tot + 63) / 64) * 64;
        if (size_t(kv) * size_t(cand_padded) * 128u * 2u <= kAttnQ8MppQPackBytes) {
            use_devq = true;
            padded_m = cand_padded;
            p_attn = pipes.q64_k32_devq;
            q_tile = 64;
            min_keys_per_split = 64;
        }
    }

    const int q_tiles_per_kv = (m_tot + q_tile - 1) / q_tile;
    const int base_tgs = std::max(1, kv * q_tiles_per_kv);
    const int cores = std::max(metal_detail::hw_topo().gpu_cores, 1);
    const int target_tgs = std::max(cores * 4, 32);

    constexpr size_t kUsablePartBytes = kAttnQ8MppPartBytes - 1024u;
    const size_t bytes_per_split = size_t(rows) * size_t(heads) * 130u * sizeof(float);
    const int max_splits_by_buf = int(kUsablePartBytes / std::max<size_t>(1u, bytes_per_split));

    int splits = 1;
    if (keys > 64 && max_splits_by_buf > 1) {
        const int want_splits = std::clamp((target_tgs + base_tgs - 1) / base_tgs, 1, 40);
        const int key_splits = int(std::max<int64_t>(1, (keys + min_keys_per_split - 1) / min_keys_per_split));
        splits = std::min({want_splits, key_splits, max_splits_by_buf});
        splits = std::max(1, splits);
    }

    size_t pm_off = 0;
    size_t pl_off = 0;
    size_t part_total_b = 0;
    if (splits > 1) {
        const size_t n_slots = size_t(rows) * size_t(heads) * size_t(splits);
        const size_t po_b = n_slots * 128u * sizeof(float);
        const size_t pm_b = n_slots * sizeof(float);
        const size_t pl_b = n_slots * sizeof(float);
        pm_off = (po_b + 255u) & ~size_t(255u);
        pl_off = (pm_off + pm_b + 255u) & ~size_t(255u);
        part_total_b = pl_off + pl_b;
        if (part_total_b > kAttnQ8MppPartBytes) return false;
    }

    void* base_part = nullptr;
    void* qpack_ptr = nullptr;
    if (!attn_q8_mpp_scratch().ensure(stream, splits > 1, use_devq, base_part, qpack_ptr)) {
        return false;
    }

    void* part_o = nullptr;
    void* part_m = nullptr;
    void* part_l = nullptr;
    if (splits > 1) {
        auto* pbytes = static_cast<uint8_t*>(base_part);
        part_o = pbytes;
        part_m = pbytes + pm_off;
        part_l = pbytes + pl_off;
    }

    const bool prof_on = __builtin_expect(strata::poly::metal_prof_any_active(), 0);
    const size_t q_b = 4ULL * size_t(rows) * size_t(heads) * 128ULL;
    const size_t at_b = at ? 8ULL : 0ULL;
    auto st = static_cast<gpu::Stream>(stream);

    const void* q_arg = q;
    size_t q_in_b = q_b;
    if (use_devq) {
        const size_t qp_b = 2ULL * size_t(kv) * size_t(padded_m) * 128ULL;
        AttnQ8MppPackQArgs pa;
        pa.q_in = q;
        pa.q_out = qpack_ptr;
        pa.rows = rows;
        pa.n_head = heads;
        pa.n_kv = kv;
        pa.padded_m = padded_m;
        pa.scale = scale;
        if (prof_on) strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, 0, 0);
        const void* refs_p[2] = {pa.q_in, pa.q_out};
        const gpu::metal::Access modes_p[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes_p[2] = {q_b, qp_b};
        const uint32_t pack_tgs = uint32_t((size_t(kv) * size_t(padded_m) + 3u) / 4u);
        auto rc = gpu::metal::dispatch(st, pipes.pack_q, &pa, sizeof(pa), {pack_tgs, 1u, 1u}, {128u, 1u, 1u},
                                       0, {refs_p, 2, true, nullptr, modes_p, sizes_p});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
        q_arg = qpack_ptr;
        q_in_b = qp_b;
    }

    AttnNvfp4MppArgs aa;
    aa.q = q_arg;
    aa.k_nvfp4 = k_nvfp4;
    aa.v_nvfp4 = v_nvfp4;
    aa.at = at;
    aa.out = out;
    aa.part_o = part_o;
    aa.part_m = part_m;
    aa.part_l = part_l;
    aa.d_tree16 = d_tree16;
    aa.pos0 = pos;
    aa.rows = rows;
    aa.n_head = heads;
    aa.n_kv = kv;
    aa.n_splits = splits;
    aa.scale = scale;
    aa.q_stride_m = padded_m;

    if (prof_on) {
        const uint64_t kv_bytes = uint64_t(keys) * uint64_t(kv) * 72ULL * 2ULL;
        const uint64_t b = 8ULL * uint64_t(rows) * uint64_t(heads) * 128ULL + kv_bytes;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, b,
                                      4ULL * uint64_t(rows) * uint64_t(heads) * uint64_t(keys) * 128ULL);
    }

    if (splits > 1) {
        const void* refs_a[6] = {aa.q, aa.k_nvfp4, aa.v_nvfp4, aa.at, base_part, d_tree16};
        const gpu::metal::Access modes_a[6] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes_a[6] = {q_in_b, 0, 0, at_b, part_total_b, 448u};
        const size_t n_refs_a = d_tree16 ? 6u : 5u;
        auto rc = gpu::metal::dispatch(st, p_attn, &aa, sizeof(aa),
                                       {uint32_t(q_tiles_per_kv), uint32_t(splits), uint32_t(kv)},
                                       {128u, 1u, 1u}, 0, {refs_a, n_refs_a, true, nullptr, modes_a, sizes_a});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));

        AttnQ8MppJoinArgs ja;
        ja.part_o = part_o;
        ja.part_m = part_m;
        ja.part_l = part_l;
        ja.out = out;
        ja.rows = rows;
        ja.n_head = heads;
        ja.n_splits = splits;
        if (prof_on) strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, 0, 0);
        const void* refs_j[2] = {base_part, out};
        const gpu::metal::Access modes_j[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes_j[2] = {part_total_b, q_b};
        rc = gpu::metal::dispatch(st, pipes.join, &ja, sizeof(ja),
                                  {uint32_t(heads), uint32_t(rows), 1u},
                                  {32u, 1u, 1u}, 0, {refs_j, 2, true, nullptr, modes_j, sizes_j});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    } else {
        const void* refs_a[6] = {aa.q, aa.k_nvfp4, aa.v_nvfp4, aa.at, out, d_tree16};
        const gpu::metal::Access modes_a[6] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes_a[6] = {q_in_b, 0, 0, at_b, q_b, 448u};
        const size_t n_refs_a = d_tree16 ? 6u : 5u;
        auto rc = gpu::metal::dispatch(st, p_attn, &aa, sizeof(aa),
                                       {uint32_t(q_tiles_per_kv), 1u, uint32_t(kv)},
                                       {128u, 1u, 1u}, 0, {refs_a, n_refs_a, true, nullptr, modes_a, sizes_a});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    }
    return true;
}

void attend(const float* q,const uint16_t* k,const uint16_t* v,int64_t pos,int rows,float*,int,float* out,
            int dim,int heads,int kv,float scale,void* s,int window,int ring,bool whole,const long long* at,int room,size_t,
            Kvq8 kq,Kvq8 vq,const float* sinks,size_t,float* ml_out) {
    if(dim<=0 || dim>1024 || dim%4 || kv<=0 || heads%kv) throw std::invalid_argument("Metal attention shape");
    if((kq.rs && kq.rs!=size_t(kv)*dim) || (vq.rs && vq.rs!=size_t(kv)*dim))
        throw std::invalid_argument("Metal q8 cache rows are kv_heads * dim codes apart");
    if(sinks) throw std::invalid_argument("Metal attention has no attention sinks (Flint)");
    if(rows<=0) return;
    if(try_attend_128_q8_mpp(q,pos,rows,out,dim,heads,kv,scale,s,window,ring,whole,at,room,kq,vq,sinks,ml_out))
        return;
    Args a;a.p[0]=q;a.p[1]=k;a.p[2]=v;a.p[3]=out;a.p[4]=at;
    a.p[5]=kq.codes;a.p[6]=kq.scales;a.p[7]=vq.codes;a.p[8]=vq.scales;a.p[10]=ml_out;
    a.dim=dim;a.heads=heads;a.kv=kv;a.pos=pos;a.rows=rows;a.scale=scale;a.window=window;a.ring=ring;a.whole=whole;
    // The keys a token of the call reads: up to its own, within the window.  A recorded launch reads its position on
    // the card and serves the contexts up to `room` rows: it is sized for the middle of them.  Without splits, a SIMD
    // group to each 128 of them or more, up to 16 (512 threads) and 16 KiB of threadgroup memory for the merge (16
    // for a head of 256, 8 for 512, 4 for 1024).  A prompt batch's rows give the card threadgroups enough: one SIMD
    // group each.
    int64_t keys=at?std::max<int64_t>(room/2,rows):pos+rows;
    if(window>0) keys=std::min<int64_t>(keys,int64_t(window)+rows);
    static const bool attn256_fast=[] {
        const char* e=strata::poly::env::env_nonempty_str("STRATA_METAL_ATTN256_FAST");
        return !(e && std::string_view(e)=="0");
    }();
    const int per=heads/kv;
    const bool is_q8=(kq.codes!=nullptr && kq.scales!=nullptr && vq.codes!=nullptr && vq.scales!=nullptr);
    const bool is_f16=(!kq.codes && !vq.codes && k!=nullptr && v!=nullptr);
    const bool opt=gpu::metal::optimize();
    if(dim==128 && per>=1 && per<=3 && rows>=1 && rows<=8 && (is_q8 || is_f16) && opt && !sinks &&
       metal_detail::attn128_g3_enabled()) {
        run_attn128_g3(q,k,v,kq,vq,pos,rows,out,heads,kv,scale,window,ring,whole,at,room,/*sink_len=*/0,ml_out,s);
        return;
    }
    const bool use_128_q8=(dim==128 && is_q8 && opt);
    const bool use_128_f16=(dim==128 && is_f16 && opt && metal_detail::attn128_f16_fast_enabled());
    const bool use_128_vec=(use_128_q8 || use_128_f16);
    const bool use_256_fast=(dim==256 && (is_q8 || is_f16) && opt && attn256_fast);
    const bool use_256_q8_g4_legacy=(!use_256_fast && dim==256 && is_q8 && per>=4 && opt);
    int g_max=1,r_max=1;
    const char* kname=nullptr;
    if(use_128_vec) {
        if(rows>=2 && rows<=8) {
            const int sw_g8=((per+7)/8)*rows;
            const int sw_r2g6=((per+5)/6)*((rows+1)/2);
            const int sw_r4g4=((per+3)/4)*((rows+3)/4);
            if(sw_g8<=sw_r2g6 && sw_g8<=sw_r4g4) {
                g_max=8;r_max=1;kname=use_128_q8?"poly_attention_128_q8_g8":"poly_attention_128_f16_g8";
            } else if(sw_r2g6<=sw_r4g4) {
                g_max=6;r_max=2;kname=use_128_q8?"poly_attention_128_q8_r2g6":"poly_attention_128_f16_r2g6";
            } else {
                g_max=4;r_max=4;kname=use_128_q8?"poly_attention_128_q8_r4g4":"poly_attention_128_f16_r4g4";
            }
        } else {
            g_max=8;r_max=1;kname=use_128_q8?"poly_attention_128_q8_g8":"poly_attention_128_f16_g8";
        }
    } else if(use_256_fast) {
        static constexpr const char* kFast256[2][2][2][4]={
            // [is_q8][is_mr][has_ring][variant: 0=g1, 1=g2, 2=g4(full), 3=g4p]
            {
                {{"poly_attention_256_f16_g1","poly_attention_256_f16_g2","poly_attention_256_f16_g4","poly_attention_256_f16_g4p"},
                 {"poly_attention_256_f16_g1_ring","poly_attention_256_f16_g2_ring","poly_attention_256_f16_g4_ring","poly_attention_256_f16_g4p_ring"}},
                {{"poly_attention_256_f16_r2g1","poly_attention_256_f16_r2g2","poly_attention_256_f16_r2g4","poly_attention_256_f16_r2g4p"},
                 {"poly_attention_256_f16_r2g1_ring","poly_attention_256_f16_r2g2_ring","poly_attention_256_f16_r2g4_ring","poly_attention_256_f16_r2g4p_ring"}},
            },
            {
                {{"poly_attention_256_q8_g1","poly_attention_256_q8_g2","poly_attention_256_q8_g4","poly_attention_256_q8_g4p"},
                 {"poly_attention_256_q8_g1_ring","poly_attention_256_q8_g2_ring","poly_attention_256_q8_g4_ring","poly_attention_256_q8_g4p_ring"}},
                {{"poly_attention_256_q8_r2g1","poly_attention_256_q8_r2g2","poly_attention_256_q8_r2g4","poly_attention_256_q8_r2g4p"},
                 {"poly_attention_256_q8_r2g1_ring","poly_attention_256_q8_r2g2_ring","poly_attention_256_q8_r2g4_ring","poly_attention_256_q8_r2g4p_ring"}},
            },
        };
        const bool is_mr=(rows>=2 && rows<=8);
        const bool has_ring=(ring>0);
        r_max=is_mr?2:1;
        int var=3;
        if(per==1) { g_max=1; var=0; }
        else if(per==2) { g_max=2; var=1; }
        else { g_max=4; var=((per%4==0) && (!is_mr || rows%2==0))?2:3; }
        kname=kFast256[is_q8?1:0][is_mr?1:0][has_ring?1:0][var];
    } else if(use_256_q8_g4_legacy) {
        g_max=4;r_max=1;kname="poly_attention_256_q8_g4_legacy";
    } else if(dim<=128) {
        g_max=4;r_max=1;kname="poly_attention_128";
    } else if(dim<=256) {
        g_max=1;r_max=1;kname="poly_attention_256";
    } else {
        g_max=1;r_max=1;kname="poly_attention";
    }
    const int nh_tile=std::min(per,g_max),n_gqa=(per+g_max-1)/g_max;
    const int r_tile=std::min(rows,r_max),r_groups=(rows+r_max-1)/r_max;
    // A token's keys among up to 32 threadgroups of 4 SIMD groups (core-scaled 8..32 for use_128_vec / use_256_fast,
    // targeting >=4 TGs/core across M1..M5) when there are 64 or more keys.  The runs meet in a scratch
    // of its own (never freed: recorded launches keep its address).
    void* scratch=nullptr;
    int splits=1;
    if(rows<32 && keys>=64) {
        int max_splits=32;
        int64_t key_splits=(keys+127)/128;
        if(use_128_vec || use_256_fast) {
            const int cores=std::max(metal_detail::hw_topo().gpu_cores,1);
            const int base_tgs=std::max(kv*n_gqa*r_groups,1);
            max_splits=std::clamp((cores*4+base_tgs-1)/base_tgs,8,32);
            if(use_256_fast && keys>=256 && base_tgs<cores*2) key_splits=(keys+63)/64;
        }
        int desired=int(std::min<int64_t>(key_splits,int64_t(max_splits)));
        desired=int(std::min<size_t>(size_t(desired),kAttnSplitFloats/(size_t(rows)*heads*(dim+2))));
        if(desired>1) {
            scratch=attn_split_scratch();
            if(scratch) splits=desired;
        }
    }
    int groups=1;
    if(splits>1) groups=4;
    else while(rows<32 && groups<16 && keys>=int64_t(groups)*256 && size_t(groups)*size_t(nh_tile)*2*(dim+2)*4<=16640) groups*=2;
    const size_t merge_bytes=(size_t(groups)*size_t(nh_tile)*(dim+2)*4+31)/16*16;
    const size_t sq_bytes=(r_max>1)?((size_t(r_tile)*size_t(nh_tile)*size_t(dim)*4+15)/16*16):0ULL;
    size_t shared=std::max(merge_bytes,sq_bytes);
    if(shared>32768) {
        while(groups>1 && ((size_t(groups)*size_t(nh_tile)*(dim+2)*4+31)/16*16)>32768) groups/=2;
        shared=std::max((size_t(groups)*size_t(nh_tile)*(dim+2)*4+31)/16*16,sq_bytes);
    }
    if(splits>1) { a.stride=splits;a.p[9]=scratch; }
    if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
        const uint64_t kv_bytes=kq.codes?(uint64_t(keys)*kv*(dim+dim/16)*2ULL):(4ULL*uint64_t(keys)*kv*dim);
        const uint64_t b=8ULL*uint64_t(rows)*heads*dim+kv_bytes;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,b,4ULL*uint64_t(rows)*heads*uint64_t(keys)*dim);
    }
    const size_t q_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const size_t at_b=at?16ULL*size_t(rows):0ULL;
    const size_t scr_b=splits>1?4ULL*size_t(splits)*size_t(rows)*size_t(heads)*size_t(dim+2):0ULL;
    const size_t ml_b=ml_out?8ULL*size_t(rows)*size_t(heads):0ULL;
    if(splits>1) {
        const void* refs1[10]={q,k,v,nullptr,at,kq.codes,kq.scales,vq.codes,vq.scales,scratch};
        const gpu::metal::Access m1[10]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t s1[10]={q_b,0,0,0,at_b,0,0,0,0,scr_b};
        run(kname,a,s,{uint32_t(kv*n_gqa),uint32_t(r_groups),uint32_t(splits)},
            {refs1,10,true,nullptr,m1,s1},uint32_t(32*groups),shared);
        const void* refs2[11]={nullptr,nullptr,nullptr,out,nullptr,nullptr,nullptr,nullptr,nullptr,scratch,ml_out};
        const gpu::metal::Access m2[11]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t s2[11]={0,0,0,q_b,0,0,0,0,0,scr_b,ml_b};
        run("poly_attention_join",a,s,{uint32_t(heads),uint32_t(rows),1},{refs2,11,true,nullptr,m2,s2});
    } else {
        const gpu::metal::Access m1[11]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t s1[11]={q_b,0,0,q_b,at_b,0,0,0,0,0,ml_b};
        run(kname,a,s,{uint32_t(kv*n_gqa),uint32_t(r_groups),uint32_t(splits)},
            {a.p,11,true,nullptr,m1,s1},uint32_t(32*groups),shared);
    }
}
size_t attend_split_floats(int,int,int,int) { return 0; } // online softmax has no score workspace
namespace {
const std::string& flash_mpp_source() {
    static const std::string source=metal_detail::read_source(STRATA_POLY_FLASH_SOURCE);
    return source;
}
const std::string& flash_mma_source() {
    static const std::string source=[] {
#if defined(STRATA_POLY_FLASH_MMA_SOURCE)
        return metal_detail::read_source(STRATA_POLY_FLASH_MMA_SOURCE);
#else
        std::string p(STRATA_POLY_FLASH_SOURCE);
        const auto slash=p.find_last_of('/');
        p=(slash==std::string::npos?std::string():p.substr(0,slash+1))+"flash_mma.metal";
        return metal_detail::read_source(p.c_str());
#endif
    }();
    return source;
}
bool flash_mma_ready() {
    static const bool ready=[] {
        try {
            std::string error;
            const char* src=flash_mma_source().c_str();
            return strata::poly::metal_detail::pipeline("poly_flash_mma",src,"poly_flash_256_mma_0",error)!=nullptr &&
                   strata::poly::metal_detail::pipeline("poly_flash_mma",src,"poly_flash_128_mma_0",error)!=nullptr &&
                   strata::poly::metal_detail::pipeline("poly_flash_mma",src,"poly_flash_64_mma_0",error)!=nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ready;
}
bool flash_mpp_ready() {
    if(metal_detail::metal_force_m3_enabled()) return false;
    static const bool ready=[] {
        try {
            if(strata::poly::env::env_flag_default("STRATA_METAL_FLASH_NO_MPP",false,strata::poly::env::BoolParse::ExactOne)) return false;
            std::string error;
            return strata::poly::metal_detail::pipeline("poly_flash",flash_mpp_source().c_str(),"poly_flash_g_64_1_0",error)!=nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ready;
}
bool flash256_fast_ready() {
    if(!flash_mpp_ready()) return false;
    static const bool ready=[] {
        try {
            std::string error;
            const char* src=flash_mpp_source().c_str();
            return strata::poly::metal_detail::pipeline("poly_flash",src,"poly_flash_pack_q_256",error)!=nullptr &&
                   strata::poly::metal_detail::pipeline("poly_flash",src,"poly_flash_256_32x32_sg4_0",error)!=nullptr &&
                   strata::poly::metal_detail::pipeline("poly_flash",src,"poly_flash_256_32x32a_sg4_0",error)!=nullptr &&
                   strata::poly::metal_detail::pipeline("poly_flash",src,"poly_flash_256_dkv_32x32_sg4",error)!=nullptr &&
                   strata::poly::metal_detail::pipeline("poly_flash",src,"poly_flash_256_dkv_64x64_sg8",error)!=nullptr &&
                   strata::poly::metal_detail::pipeline("poly_flash",src,"poly_flash_256_tgq_32x32_sg4",error)!=nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ready;
}
bool flash128_fast_ready() {
    if(!flash_mpp_ready()) return false;
    static const bool ready=[] {
        try {
            std::string error;
            const char* src=flash_mpp_source().c_str();
            return strata::poly::metal_detail::pipeline("poly_flash",src,"poly_flash_pack_q_128",error)!=nullptr &&
                   strata::poly::metal_detail::pipeline("poly_flash",src,"poly_flash_128_32x32d_0",error)!=nullptr &&
                   strata::poly::metal_detail::pipeline("poly_flash",src,"poly_flash_128_64x64_0",error)!=nullptr &&
                   strata::poly::metal_detail::pipeline("poly_flash",src,"poly_flash_128_32x64_0",error)!=nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ready;
}
const std::string& flash_gqa_dkv_source() {
    static const std::string source=std::string("#define POLY_FLASH128_GQA_DKV 1\n")+flash_mpp_source();
    return source;
}
bool flash128_gqa_dkv_ready() {
    static const bool ready=[] {
        if(!flash_mpp_ready()) return false;
        std::string error;
        const char* src=flash_gqa_dkv_source().c_str();
        auto* p_dq=strata::poly::metal_detail::pipeline("poly_flash_gqa16_dkv",src,"poly_q8_to_f16_kv_128",error);
        auto* p_fa=strata::poly::metal_detail::pipeline("poly_flash_gqa16_dkv",src,"poly_flash_128_gqa16_32x64_dkv_f16",error);
        return p_dq && gpu::metal::max_threads(p_dq)>=256u &&
               p_fa && gpu::metal::max_threads(p_fa)>=128u;
    }();
    return ready;
}
struct FlashQStore {
    struct Slot {
        void* buf=nullptr;
        size_t cap=0;
    };
    std::mutex mu;
    std::unordered_map<void*,Slot> slots;
    std::vector<void*> retired;
    ~FlashQStore() {
        bool any=!retired.empty();
        for(const auto& kv_it:slots) if(kv_it.second.buf) any=true;
        if(any) {
            gpu::device_synchronize();
            for(const auto& kv_it:slots) if(kv_it.second.buf) gpu::free_device(kv_it.second.buf);
            for(void* p:retired) gpu::free_device(p);
        }
    }
    void* ensure(void* st,size_t need,size_t max_bytes=size_t(64)<<20) {
        if(need==0 || need>max_bytes) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        Slot& sl=slots[st];
        if(sl.buf && sl.cap>=need) return sl.buf;
        size_t alloc_bytes=size_t(1u)<<20;
        while(alloc_bytes<need && alloc_bytes<max_bytes) alloc_bytes<<=1;
        if(alloc_bytes>max_bytes) alloc_bytes=max_bytes;
        void* next=nullptr;
        if(gpu::malloc_device_raw(&next,alloc_bytes)!=gpu::kSuccess) {
            (void)gpu::get_last_error();
            return nullptr;
        }
        if(sl.buf) retired.push_back(sl.buf);
        sl.buf=next;
        sl.cap=alloc_bytes;
        return sl.buf;
    }
};
FlashQStore& flash_q_store() {
    static FlashQStore store;
    return store;
}
// Non-captured prefill-only scratch for Q8_0 / NVFP4 -> FP16 KV pre-dequantize.
// Frees the previous buffer immediately after syncing ONLY that stream on growth (no permanent retired doubling),
// and releases cleanly on end_read() / teardown so persistent VRAM drops to 0 B after prefill.
struct FlashKv16Store {
    struct Slot {
        void* buf=nullptr;
        size_t cap=0;
    };
    std::mutex mu;
    std::unordered_map<void*,Slot> slots;
    std::atomic<size_t> total_bytes{0};
    ~FlashKv16Store() {
        bool any=false;
        for(const auto& kv_it:slots) if(kv_it.second.buf) any=true;
        if(any) {
            gpu::device_synchronize();
            for(const auto& kv_it:slots) if(kv_it.second.buf) gpu::free_device(kv_it.second.buf);
        }
        total_bytes.store(0,std::memory_order_relaxed);
    }
    void* ensure(void* st,size_t need,size_t max_bytes) {
        if(need==0 || need>max_bytes) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        Slot& sl=slots[st];
        if(sl.buf && sl.cap>=need) return sl.buf;
        if(gpu::stream_capturing(static_cast<gpu::Stream>(st))) return nullptr;
        constexpr size_t kStep16M=size_t(16u)<<20;
        size_t alloc_bytes=0;
        if(need<=kStep16M) {
            alloc_bytes=size_t(1u)<<20;
            while(alloc_bytes<need && alloc_bytes<kStep16M) alloc_bytes<<=1;
        } else {
            alloc_bytes=((need+kStep16M-1u)/kStep16M)*kStep16M;
        }
        if(alloc_bytes>max_bytes) alloc_bytes=max_bytes;
        if(sl.buf) {
            gpu::stream_synchronize(static_cast<gpu::Stream>(st));
            gpu::free_device(sl.buf);
            total_bytes.fetch_sub(sl.cap,std::memory_order_relaxed);
            sl.buf=nullptr;
            sl.cap=0;
        }
        void* next=nullptr;
        if(gpu::malloc_device_raw(&next,alloc_bytes)!=gpu::kSuccess) {
            (void)gpu::get_last_error();
            return nullptr;
        }
        sl.buf=next;
        sl.cap=alloc_bytes;
        total_bytes.fetch_add(alloc_bytes,std::memory_order_relaxed);
        return sl.buf;
    }
    void release_stream(void* st) noexcept {
        if(gpu::stream_capturing(static_cast<gpu::Stream>(st))) return;
        std::lock_guard<std::mutex> lk(mu);
        auto it=slots.find(st);
        if(it==slots.end() || !it->second.buf) return;
        gpu::stream_synchronize(static_cast<gpu::Stream>(st));
        gpu::free_device(it->second.buf);
        const size_t freed=it->second.cap;
        it->second.buf=nullptr;
        it->second.cap=0;
        slots.erase(it);
        total_bytes.fetch_sub(freed,std::memory_order_relaxed);
    }
    size_t allocated_bytes() const noexcept {
        return total_bytes.load(std::memory_order_relaxed);
    }
};
FlashKv16Store& flash_kv16_store() {
    static FlashKv16Store store;
    return store;
}
}
namespace metal_detail {
bool attn128_f16_fast_enabled() noexcept {
    const int ov=g_attn128_f16_fast_override.load(std::memory_order_acquire);
    if(__builtin_expect(ov>=0,0)) return ov!=0;
    static const bool env_on=(parse_optional_bool_env("STRATA_METAL_ATTN128_F16_FAST")==1);
    return env_on;
}
void set_attn128_f16_fast_for_test(int mode) noexcept {
    g_attn128_f16_fast_override.store(mode,std::memory_order_release);
}
bool attn128_g3_enabled() noexcept {
    const int ov=g_attn128_g3_override.load(std::memory_order_acquire);
    if(__builtin_expect(ov>=0,0)) return ov!=0;
    static const bool env_on=(parse_optional_bool_env("STRATA_METAL_ATTN128_G3")==1);
    return env_on;
}
void set_attn128_g3_for_test(int mode) noexcept {
    g_attn128_g3_override.store(mode,std::memory_order_release);
}
void attend_128_g3(const float* q,const uint16_t* kcache,const uint16_t* vcache,Kvq8 kq,Kvq8 vq,int64_t pos,
                   int rows,float* out,int dim,int n_head,int kv_heads,float scale,int window,int ring,bool whole,
                   const long long* at,int room,int sink_len,float* ml_out,void* stream) {
    if(rows<=0) return;
    if(dim!=128 || kv_heads<=0 || n_head<=0 || (n_head%kv_heads)!=0 || rows>8) {
        throw std::invalid_argument("Metal attend_128_g3: unsupported shape (requires dim==128, 1<=rows<=8)");
    }
    const int per=n_head/kv_heads;
    if(per<1 || per>3) {
        throw std::invalid_argument("Metal attend_128_g3: requires 1 <= n_head / kv_heads <= 3");
    }
    if(at!=nullptr && room<1) {
        throw std::invalid_argument("Metal attend_128_g3: at != nullptr requires room >= 1");
    }
    if(!q || !out) {
        throw std::invalid_argument("Metal attend_128_g3: null q or out pointer");
    }
    const bool is_q8=(kq.codes!=nullptr || kq.scales!=nullptr || vq.codes!=nullptr || vq.scales!=nullptr);
    if(is_q8) {
        if(!kq.codes || !kq.scales || !vq.codes || !vq.scales) {
            throw std::invalid_argument("Metal attend_128_g3: incomplete Q8_0 KV pointers");
        }
        if((kq.rs && kq.rs!=size_t(kv_heads)*128u) || (vq.rs && vq.rs!=size_t(kv_heads)*128u)) {
            throw std::invalid_argument("Metal attend_128_g3: q8 cache rows must be kv_heads * 128 codes apart");
        }
    } else if(!kcache || !vcache) {
        throw std::invalid_argument("Metal attend_128_g3: null FP16 KV pointers");
    }
    if(ring>0 && sink_len>0) {
        throw std::invalid_argument("Metal attend_128_g3: ring > 0 cannot be combined with sink_len > 0");
    }
    run_attn128_g3(q,kcache,vcache,kq,vq,pos,rows,out,n_head,kv_heads,scale,window,ring,whole,at,room,
                   std::max(sink_len,0),ml_out,stream);
}
const char* metal_flash_backend_name() {
    if(flash_mpp_ready()) return "metal4";
    if(flash_mma_ready()) return "metal3-mma";
    return "scalar";
}
}
void attend_batch(void*,const float* q,const uint16_t* k,const uint16_t* v,int64_t pos,int rows,float* score,
                  size_t score_n,float*,float* out,int dim,int heads,int kv,float scale,void* s,int window,int ring,
                  bool whole,Kvq8 kq,Kvq8 vq,uint16_t*,uint16_t*,size_t,const float* sinks,float* ml_out,
                  const AttnBias* bias) {
    if(bias) throw std::invalid_argument("Metal attention has no bias by distance (Inkling 2)");
    const bool common_ok=(dim==64 || dim==128 || dim==256 || (dim==512 && !kq.codes)) && !sinks && kv>0 && heads%kv==0 && gpu::metal::optimize() &&
                         (!kq.codes || ((!kq.rs || kq.rs==size_t(kv)*dim) && (!vq.rs || vq.rs==size_t(kv)*dim)));
    if(!common_ok || rows<=0) {
        attend(q,k,v,pos,rows,score,rows,out,dim,heads,kv,scale,s,window,ring,whole,nullptr,0,score_n,kq,vq,sinks,0,ml_out);
        return;
    }
    enum class Flash256Mode : int {
        Legacy=0, Auto=1,
        Dev32x32=2, Dev32x32a=3, Dev64x32=4, Dev64x32a=5, Dev64x32Sg8=6, Dev64x32aSg8=7,
        Dkv32x32=8, Dkv32x64=9, Dkv32x64Sg8=10, Dkv64x32=11, Dkv64x64=12, Dkv64x64Sg8=13,
        Tgq32x32=14, Tgq32x64=15, Tgq32x64Sg8=16
    };
    static const Flash256Mode flash256_mode=[] {
        const char* e=strata::poly::env::env_nonempty_str("STRATA_METAL_FLASH256_FAST");
        if(!e || std::string_view(e)=="1" || std::string_view(e)=="auto") return Flash256Mode::Auto;
        const std::string_view v(e);
        if(v=="0") return Flash256Mode::Legacy;
        if(v=="32x32") return Flash256Mode::Dev32x32;
        if(v=="32x32a") return Flash256Mode::Dev32x32a;
        if(v=="64x32") return Flash256Mode::Dev64x32;
        if(v=="64x32a") return Flash256Mode::Dev64x32a;
        if(v=="64x32_sg8") return Flash256Mode::Dev64x32Sg8;
        if(v=="64x32a_sg8") return Flash256Mode::Dev64x32aSg8;
        if(v=="dkv_32x32") return Flash256Mode::Dkv32x32;
        if(v=="dkv_32x64") return Flash256Mode::Dkv32x64;
        if(v=="dkv_32x64_sg8") return Flash256Mode::Dkv32x64Sg8;
        if(v=="dkv_64x32") return Flash256Mode::Dkv64x32;
        if(v=="dkv_64x64") return Flash256Mode::Dkv64x64;
        if(v=="dkv_64x64_sg8") return Flash256Mode::Dkv64x64Sg8;
        if(v=="tgq_32x32") return Flash256Mode::Tgq32x32;
        if(v=="tgq_32x64") return Flash256Mode::Tgq32x64;
        if(v=="tgq_32x64_sg8") return Flash256Mode::Tgq32x64Sg8;
        return Flash256Mode::Auto;
    }();
    static const bool flash256_mma=[] {
        const char* e=strata::poly::env::env_nonempty_str("STRATA_METAL_FLASH256_MMA");
        return !(e && std::string_view(e)=="0");
    }();
    // A head of 512 (Gemma 4's global layers) has its own simdgroup-matrix kernel in flash_mma.metal (pure Metal 3, so
    // it runs with or without Metal 4 / MPP) for 1 to 8 query heads a KV head over an fp16 cache;
    // STRATA_METAL_FLASH512_MMA=0 sends it back to poly_attention.  A Q8_0 cache stays on poly_attention (common_ok):
    // flash_mma.metal has the kernel's Q8_0 variant, but no Metal model reads a 512-wide head from a Q8_0 cache yet
    // (Gemma 4 has no int8 cache on Metal), so nothing has checked it end to end.
    static const bool flash512_mma=[] {
        const char* e=strata::poly::env::env_nonempty_str("STRATA_METAL_FLASH512_MMA");
        return !(e && std::string_view(e)=="0");
    }();
    const int per=heads/kv;
    const bool mma_ok=flash_mma_ready();
    const bool mpp_ok=flash_mpp_ready();
    const bool use_256_fast=(dim==256 && mpp_ok && flash256_mode!=Flash256Mode::Legacy && flash256_fast_ready());
    const bool use_256_mma=(dim==256 && per>=1 && per<=8 && flash256_mma && mma_ok);
    const bool use_512_mma=(dim==512 && per>=1 && per<=8 && flash512_mma && mma_ok);
    const bool use_mpp=(!use_256_mma && dim!=512 && mpp_ok);
    const bool use_d_mma=(!use_256_mma && !use_mpp && mma_ok && (dim==64 || dim==128));
    if(!use_256_fast && !use_256_mma && !use_512_mma && !use_mpp && !use_d_mma) {
        attend(q,k,v,pos,rows,score,rows,out,dim,heads,kv,scale,s,window,ring,whole,nullptr,0,score_n,kq,vq,sinks,0,ml_out);
        return;
    }
    const bool is_q8=kq.codes!=nullptr;
    Args a;a.p[0]=q;a.p[1]=k;a.p[2]=v;a.p[3]=out;
    a.p[5]=kq.codes;a.p[6]=kq.scales;a.p[7]=vq.codes;a.p[8]=vq.scales;a.p[10]=ml_out;
    a.dim=dim;a.heads=heads;a.kv=kv;a.pos=pos;a.rows=rows;a.scale=scale;a.window=window;a.ring=ring;a.whole=whole;
    const int64_t first=window>0?std::max<int64_t>(0,pos-window+1):0;
    const int64_t keys=std::max<int64_t>(0LL,pos+rows-first);
    const size_t q_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    auto push_attn_prof=[&](size_t q_read_b) {
        if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
            const uint64_t kv_bytes=is_q8?(2ULL*uint64_t(keys)*kv*(dim+dim/16)):(4ULL*uint64_t(keys)*kv*dim);
            const uint64_t b=uint64_t(q_read_b)+uint64_t(q_b)+kv_bytes;
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,b,4ULL*uint64_t(rows)*heads*uint64_t(keys)*dim);
        }
    };
    const size_t ml_b=ml_out?8ULL*size_t(rows)*size_t(heads):0ULL;
    const gpu::metal::Access mf[11]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                     gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                     gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sf[11]={q_b,0,0,q_b,0,0,0,0,0,0,ml_b};
    if(use_256_fast) {
        const bool is_apple10=metal_detail::hw_topo().is_apple10;
        // Apple10 >= 64 GiB verified tier: dequantize linear Q8_0 KV once into transient FP16 scratch
        // (released back to 0 B on end_read() via Engine::release_muse_prefill_scratch()) and run
        // poly_flash_256_tgq_32x64_sg4 directly.
        if(is_q8 && ring==0 && rows>=128 &&
           flash256_mode==Flash256Mode::Auto &&
           metal_detail::metal_apple10_64g_fast_enabled() &&
           !gpu::stream_capturing(static_cast<gpu::Stream>(s)) &&
           kq.scales && vq.codes && vq.scales &&
           ((uintptr_t(kq.codes)|uintptr_t(vq.codes))&15ULL)==0ULL &&
           pos>=0 && pos<=int64_t(INT_MAX)-int64_t(rows)) {
            constexpr size_t kMaxKv16Scratch=size_t(512)<<20;
            const uint64_t k_len=uint64_t(pos)+uint64_t(rows);
            const uint64_t max_klen_by_bytes=(uint64_t(kMaxKv16Scratch)/1024ULL)/uint64_t(kv);
            if(k_len>0 && k_len<=max_klen_by_bytes) {
                const uint64_t total_blocks=k_len*uint64_t(kv)*8ULL;
                const uint64_t k_codes_b=k_len*uint64_t(kv)*256ULL;
                const uint64_t k_scales_b=k_len*uint64_t(kv)*16ULL;
                const uint64_t kv_plane_b=((k_codes_b*2ULL)+255ULL)&~uint64_t(255ULL);
                const uint64_t kv_total_b=kv_plane_b*2ULL;
                if(total_blocks<=uint64_t(UINT32_MAX-255u) && kv_total_b<=kMaxKv16Scratch) {
                    void* kv16=flash_kv16_store().ensure(s,size_t(kv_total_b),kMaxKv16Scratch);
                    if(kv16) {
                        void* k16=kv16;
                        void* v16=static_cast<uint8_t*>(kv16)+kv_plane_b;
                        Args adq;
                        adq.p[1]=k16; adq.p[2]=v16;
                        adq.p[5]=kq.codes; adq.p[6]=kq.scales;
                        adq.p[7]=vq.codes; adq.p[8]=vq.scales;
                        adq.pos=int64_t(k_len); adq.dim=256; adq.kv=kv;
                        const void* refs_dq[5]={kq.codes,kq.scales,vq.codes,vq.scales,kv16};
                        const gpu::metal::Access m_dq[5]={gpu::metal::Access::R,gpu::metal::Access::R,
                                                          gpu::metal::Access::R,gpu::metal::Access::R,
                                                          gpu::metal::Access::W};
                        const size_t s_dq[5]={size_t(k_codes_b),size_t(k_scales_b),
                                              size_t(k_codes_b),size_t(k_scales_b),
                                              size_t(kv_total_b)};
                        if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
                            const uint64_t dq_bytes=2ULL*(k_codes_b+k_scales_b)+kv_total_b;
                            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,dq_bytes,0);
                        }
                        const uint32_t dq_grid=uint32_t((total_blocks+255ULL)/256ULL);
                        run("poly_dequant_q8_kv_256_f16",adq,s,{dq_grid,1u,1u},
                            {refs_dq,5,true,nullptr,m_dq,s_dq},256u);

                        Args af=a;
                        af.p[1]=k16; af.p[2]=v16;
                        af.p[5]=nullptr; af.p[6]=nullptr; af.p[7]=nullptr; af.p[8]=nullptr;
                        const size_t sf_dkv[11]={q_b,size_t(kv_plane_b),size_t(kv_plane_b),q_b,0,0,0,0,0,0,ml_b};
                        const uint32_t m_tot=uint32_t(rows*per);
                        const uint32_t n_qtiles=(m_tot+31u)/32u;
                        if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
                            const uint64_t kv_bytes=4ULL*uint64_t(keys)*uint64_t(kv)*256ULL;
                            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                                          2ULL*uint64_t(q_b)+kv_bytes,
                                                          4ULL*uint64_t(rows)*uint64_t(heads)*uint64_t(keys)*256ULL);
                        }
                        metal_detail::dispatch("poly_flash",flash_mpp_source(),"poly_flash_256_tgq_32x64_sg4",af,s,
                                               {n_qtiles,uint32_t(kv),1},
                                               128u,{af.p,11,true,nullptr,mf,sf_dkv});
                        return;
                    }
                }
            }
        }
        const bool can_devkv=(!is_q8 && ring==0);
        const Flash256Mode v1_fallback=is_apple10 ? Flash256Mode::Dev32x32 : Flash256Mode::Dev32x32a;
        auto is_devkv_mode=[](Flash256Mode m) {
            return int(m)>=int(Flash256Mode::Dkv32x32);
        };
        auto is_tgq_mode=[](Flash256Mode m) {
            return int(m)>=int(Flash256Mode::Tgq32x32);
        };
        Flash256Mode chosen=flash256_mode;
        if(chosen==Flash256Mode::Auto) {
            chosen=can_devkv ? (is_apple10 ? Flash256Mode::Tgq32x64 : Flash256Mode::Dkv32x64)
                             : v1_fallback;
        } else if(is_devkv_mode(chosen) && !can_devkv) {
            chosen=v1_fallback;
        }
        const uint32_t m_tot=uint32_t(rows*per);
        if(is_tgq_mode(chosen)) {
            int qb=32;
            uint32_t threads=128u;
            const char* kname=nullptr;
            switch(chosen) {
            case Flash256Mode::Tgq32x64:
                qb=32; threads=128u; kname="poly_flash_256_tgq_32x64_sg4"; break;
            case Flash256Mode::Tgq32x64Sg8:
                qb=32; threads=256u; kname="poly_flash_256_tgq_32x64_sg8"; break;
            case Flash256Mode::Tgq32x32:
            default:
                qb=32; threads=128u; kname="poly_flash_256_tgq_32x32_sg4"; break;
            }
            const uint32_t n_qtiles=(m_tot+uint32_t(qb)-1u)/uint32_t(qb);
            push_attn_prof(q_b);
            metal_detail::dispatch("poly_flash",flash_mpp_source(),kname,a,s,
                                   {n_qtiles,uint32_t(kv),1},
                                   threads,{a.p,11,true,nullptr,mf,sf});
            return;
        }
        const size_t qh_b=2ULL*size_t(rows)*size_t(heads)*256ULL;
        void* qh=flash_q_store().ensure(s,qh_b,size_t(32)<<20);
        if(qh) {
            Args ap; ap.p[0]=q; ap.p[9]=qh; ap.heads=heads; ap.kv=kv; ap.rows=rows;
            const void* refs_p[2]={q,qh};
            const gpu::metal::Access mp[2]={gpu::metal::Access::R,gpu::metal::Access::W};
            const size_t sp_b[2]={q_b,qh_b};
            if(__builtin_expect(strata::poly::metal_prof_any_active(),0))
                strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,q_b+qh_b,0);
            const uint32_t pack_groups=uint32_t((uint64_t(rows)*uint64_t(heads)+3ULL)/4ULL);
            metal_detail::dispatch("poly_flash",flash_mpp_source(),"poly_flash_pack_q_256",ap,s,
                                   {pack_groups,1,1},128u,{refs_p,2,true,nullptr,mp,sp_b});

            int qb=64;
            uint32_t threads=128u;
            const char* kname=nullptr;
            switch(chosen) {
            case Flash256Mode::Dev32x32:
                qb=32; threads=128u; kname=is_q8?"poly_flash_256_32x32_sg4_1":"poly_flash_256_32x32_sg4_0"; break;
            case Flash256Mode::Dev32x32a:
                qb=32; threads=128u; kname=is_q8?"poly_flash_256_32x32a_sg4_1":"poly_flash_256_32x32a_sg4_0"; break;
            case Flash256Mode::Dev64x32a:
                qb=64; threads=128u; kname=is_q8?"poly_flash_256_64x32a_sg4_1":"poly_flash_256_64x32a_sg4_0"; break;
            case Flash256Mode::Dev64x32Sg8:
                qb=64; threads=256u; kname=is_q8?"poly_flash_256_64x32_sg8_1":"poly_flash_256_64x32_sg8_0"; break;
            case Flash256Mode::Dev64x32aSg8:
                qb=64; threads=256u; kname=is_q8?"poly_flash_256_64x32a_sg8_1":"poly_flash_256_64x32a_sg8_0"; break;
            case Flash256Mode::Dkv32x32:
                qb=32; threads=128u; kname="poly_flash_256_dkv_32x32_sg4"; break;
            case Flash256Mode::Dkv32x64:
                qb=32; threads=128u; kname="poly_flash_256_dkv_32x64_sg4"; break;
            case Flash256Mode::Dkv32x64Sg8:
                qb=32; threads=256u; kname="poly_flash_256_dkv_32x64_sg8"; break;
            case Flash256Mode::Dkv64x32:
                qb=64; threads=128u; kname="poly_flash_256_dkv_64x32_sg4"; break;
            case Flash256Mode::Dkv64x64:
                qb=64; threads=128u; kname="poly_flash_256_dkv_64x64_sg4"; break;
            case Flash256Mode::Dkv64x64Sg8:
                qb=64; threads=256u; kname="poly_flash_256_dkv_64x64_sg8"; break;
            case Flash256Mode::Dev64x32:
            default:
                qb=64; threads=128u; kname=is_q8?"poly_flash_256_64x32_sg4_1":"poly_flash_256_64x32_sg4_0"; break;
            }
            Args af=a; af.p[0]=nullptr; af.p[9]=qh;
            const size_t sf_d[11]={0,0,0,q_b,0,0,0,0,0,qh_b,ml_b};
            const uint32_t n_qtiles=(m_tot+uint32_t(qb)-1u)/uint32_t(qb);
            push_attn_prof(qh_b);
            metal_detail::dispatch("poly_flash",flash_mpp_source(),kname,af,s,
                                   {n_qtiles,uint32_t(kv),1},
                                   threads,{af.p,11,true,nullptr,mf,sf_d});
            return;
        }
    }
    if(use_512_mma) {
        const int qt=8/per;
        push_attn_prof(q_b);
        metal_detail::dispatch("poly_flash_mma",flash_mma_source(),"poly_flash_512_mma_0",a,s,
                               {uint32_t(kv),uint32_t((rows+qt-1)/qt),1},128u,{a.p,11,true,nullptr,mf,sf});
        return;
    }
    if(use_256_mma) {
        const int qt=8/per;
        const char* name=is_q8?"poly_flash_256_mma_1":"poly_flash_256_mma_0";
        push_attn_prof(q_b);
        metal_detail::dispatch("poly_flash_mma",flash_mma_source(),name,a,s,{uint32_t(kv),uint32_t((rows+qt-1)/qt),1},
                               128u,{a.p,11,true,nullptr,mf,sf});
        return;
    }
    if(use_mpp) {
        if(dim==128) {
            // Apple10 GQA-16 direct-device-KV path (verified tier default or C++ override).
            // FP16 KV requires linear contiguous KV (ring==0, or non-wrapping SWA with pos + rows <= ring);
            // Q8_0 KV additionally supports ring-buffered SWA via poly_q8_to_f16_kv_128 linearization.
            const bool linear_kv=(ring==0) ||
                                 (ring>0 && pos>=0 && rows>=1 &&
                                  uint64_t(pos)+uint64_t(rows)<=uint64_t(ring));
            const int64_t first_kv=(is_q8 && ring>0 && window>0 && pos>int64_t(window)-1)
                                       ? (pos-int64_t(window)+1)
                                       : 0;
            const uint64_t k_len=(pos>=0 && rows>=1 && pos>=first_kv)
                                     ? (uint64_t(pos-first_kv)+uint64_t(rows))
                                     : 0ULL;
            const bool swa_ring_ok=is_q8 && ring>0 && window>0 && pos>=0 && rows>=1 &&
                                   k_len>0 && k_len<=uint64_t(ring);
            const bool kv_ok=linear_kv || swa_ring_ok;
            const bool gqa_dkv_can_q8=!is_q8 ||
                                        (window>=0 && kq.scales && vq.codes && vq.scales &&
                                         ((uintptr_t(kq.codes)|uintptr_t(vq.codes))&15ULL)==0ULL &&
                                         !gpu::stream_capturing(static_cast<gpu::Stream>(s)));
            if(flash128_gqa_dkv_enabled() && metal_detail::hw_topo().is_apple10 &&
               per==16 && kv>=1 && rows>=1 && pos>=0 && kv_ok &&
               int64_t(rows)<=int64_t(INT_MAX/16) &&
               k_len<=uint64_t(INT_MAX) &&
               gqa_dkv_can_q8 && flash128_gqa_dkv_ready()) {
                const uint32_t m_tot=uint32_t(rows)*uint32_t(per);
                const uint32_t n_qtiles=(m_tot+31u)/32u;
                if(!is_q8) {
                    if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
                        const uint64_t kv_bytes=4ULL*uint64_t(keys)*uint64_t(kv)*128ULL;
                        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                                      2ULL*uint64_t(q_b)+kv_bytes,
                                                      4ULL*uint64_t(rows)*uint64_t(heads)*uint64_t(keys)*128ULL);
                    }
                    metal_detail::dispatch("poly_flash_gqa16_dkv",flash_gqa_dkv_source(),"poly_flash_128_gqa16_32x64_dkv_f16",a,s,
                                           {n_qtiles,uint32_t(kv),1},128u,{a.p,11,true,nullptr,mf,sf});
                    return;
                }
                constexpr size_t kMaxKv16Scratch=size_t(512)<<20;
                const uint64_t max_klen_by_bytes=(uint64_t(kMaxKv16Scratch)/512ULL)/uint64_t(kv);
                if(k_len>0 && k_len<=max_klen_by_bytes) {
                    const uint64_t total_blocks=k_len*uint64_t(kv)*4ULL;
                    const uint64_t dst_codes_b=k_len*uint64_t(kv)*128ULL;
                    const uint64_t dst_scales_b=k_len*uint64_t(kv)*8ULL;
                    const uint64_t src_rows=(ring>0) ? uint64_t(ring) : k_len;
                    const uint64_t src_codes_b=src_rows*uint64_t(kv)*128ULL;
                    const uint64_t src_scales_b=src_rows*uint64_t(kv)*8ULL;
                    const uint64_t kv_plane_b=((dst_codes_b*2ULL)+255ULL)&~uint64_t(255ULL);
                    const uint64_t kv_total_b=kv_plane_b*2ULL;
                    if(total_blocks<=uint64_t(UINT32_MAX) && kv_total_b<=kMaxKv16Scratch) {
                        void* kv16=flash_kv16_store().ensure(s,size_t(kv_total_b),kMaxKv16Scratch);
                        if(kv16) {
                            void* k16=kv16;
                            void* v16=static_cast<uint8_t*>(kv16)+kv_plane_b;
                            Args adq{};
                            adq.p[1]=k16; adq.p[2]=v16;
                            adq.p[5]=kq.codes; adq.p[6]=kq.scales;
                            adq.p[7]=vq.codes; adq.p[8]=vq.scales;
                            adq.pos=int64_t(k_len); adq.dim=128; adq.kv=kv;
                            adq.ring=(ring>0 && (first_kv>0 || !linear_kv)) ? ring : 0;
                            adq.rows=(adq.ring>0) ? int(uint64_t(first_kv)%uint64_t(ring)) : 0;
                            const void* refs_dq[5]={kq.codes,kq.scales,vq.codes,vq.scales,kv16};
                            const gpu::metal::Access m_dq[5]={gpu::metal::Access::R,gpu::metal::Access::R,
                                                              gpu::metal::Access::R,gpu::metal::Access::R,
                                                              gpu::metal::Access::W};
                            const size_t s_dq[5]={size_t(src_codes_b),size_t(src_scales_b),
                                                  size_t(src_codes_b),size_t(src_scales_b),
                                                  size_t(kv_total_b)};
                            if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
                                const uint64_t dq_bytes=2ULL*(dst_codes_b+dst_scales_b)+kv_total_b;
                                strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,dq_bytes,0);
                            }
                            const uint32_t dq_grid=uint32_t((total_blocks+255ULL)/256ULL);
                            metal_detail::dispatch("poly_flash_gqa16_dkv",flash_gqa_dkv_source(),"poly_q8_to_f16_kv_128",adq,s,
                                                   {dq_grid,1,1},256u,{refs_dq,5,true,nullptr,m_dq,s_dq});
                            Args af=a;
                            af.p[1]=k16; af.p[2]=v16;
                            af.p[5]=nullptr; af.p[6]=nullptr; af.p[7]=nullptr; af.p[8]=nullptr;
                            af.pos=pos-first_kv;
                            af.ring=0;
                            const size_t sf_dkv[11]={q_b,size_t(kv_plane_b),size_t(kv_plane_b),q_b,0,0,0,0,0,0,ml_b};
                            if(__builtin_expect(strata::poly::metal_prof_any_active(),0)) {
                                const uint64_t kv_bytes=4ULL*uint64_t(keys)*uint64_t(kv)*128ULL;
                                strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                                              2ULL*uint64_t(q_b)+kv_bytes,
                                                              4ULL*uint64_t(rows)*uint64_t(heads)*uint64_t(keys)*128ULL);
                            }
                            metal_detail::dispatch("poly_flash_gqa16_dkv",flash_gqa_dkv_source(),"poly_flash_128_gqa16_32x64_dkv_f16",af,s,
                                                   {n_qtiles,uint32_t(kv),1},128u,{af.p,11,true,nullptr,mf,sf_dkv});
                            return;
                        }
                    }
                }
            }
            enum class Flash128Mode : int { Legacy=0, Auto=1, Dev32x32=2, Dev64x64=3, Dev64x32=4, Tg32x64=5 };
            static const Flash128Mode flash128_mode=[] {
                const char* e=strata::poly::env::env_nonempty_str("STRATA_METAL_FLASH128_FAST");
                if(!e || std::string_view(e)=="1") return Flash128Mode::Auto;
                const std::string v(e);
                if(v=="0") return Flash128Mode::Legacy;
                if(v=="32x32d") return Flash128Mode::Dev32x32;
                if(v=="64x64") return Flash128Mode::Dev64x64;
                if(v=="64x32") return Flash128Mode::Dev64x32;
                if(v=="32x64") return Flash128Mode::Tg32x64;
                return Flash128Mode::Auto;
            }();
            if(flash128_mode!=Flash128Mode::Legacy && flash128_fast_ready()) {
                const bool is_apple10=metal_detail::hw_topo().is_apple10;
                Flash128Mode chosen=flash128_mode;
                if(chosen==Flash128Mode::Auto) {
                    chosen=(is_apple10 && rows>128)?Flash128Mode::Dev64x64:Flash128Mode::Dev32x32;
                }
                if(chosen!=Flash128Mode::Tg32x64) {
                    const size_t qh_b=2ULL*size_t(rows)*size_t(heads)*128ULL;
                    void* qh=flash_q_store().ensure(s,qh_b,size_t(64)<<20);
                    if(qh) {
                        Args ap; ap.p[0]=q; ap.p[9]=qh; ap.heads=heads; ap.rows=rows;
                        const void* refs_p[2]={q,qh};
                        const gpu::metal::Access mp[2]={gpu::metal::Access::R,gpu::metal::Access::W};
                        const size_t sp_b[2]={q_b,qh_b};
                        if(__builtin_expect(strata::poly::metal_prof_any_active(),0))
                            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,q_b+qh_b,0);
                        const uint32_t pack_groups=uint32_t((uint64_t(rows)*uint64_t(heads)+3ULL)/4ULL);
                        metal_detail::dispatch("poly_flash",flash_mpp_source(),"poly_flash_pack_q_128",ap,s,
                                               {pack_groups,1,1},128u,{refs_p,2,true,nullptr,mp,sp_b});

                        Args af=a; af.p[0]=nullptr; af.p[9]=qh;
                        size_t sf_d[11]={0,0,0,q_b,0,0,0,0,0,qh_b,ml_b};
                        int qb=32;
                        const char* kname=nullptr;
                        switch(chosen) {
                        case Flash128Mode::Dev64x64:
                            qb=64; kname=is_q8?"poly_flash_128_64x64_1":"poly_flash_128_64x64_0"; break;
                        case Flash128Mode::Dev64x32:
                            qb=64; kname=is_q8?"poly_flash_128_64x32_1":"poly_flash_128_64x32_0"; break;
                        case Flash128Mode::Dev32x32:
                        default:
                            qb=32; kname=is_q8?"poly_flash_128_32x32d_1":"poly_flash_128_32x32d_0"; break;
                        }
                        const uint32_t n_qtiles=uint32_t((rows+qb-1)/qb);
                        push_attn_prof(qh_b);
                        metal_detail::dispatch("poly_flash",flash_mpp_source(),kname,af,s,
                                               {n_qtiles*uint32_t(per),uint32_t(kv),1},
                                               128u,{af.p,11,true,nullptr,mf,sf_d});
                        return;
                    }
                }
                const char* kname=is_q8?"poly_flash_128_32x64_1":"poly_flash_128_32x64_0";
                const uint32_t n_qtiles=uint32_t((rows+31)/32);
                push_attn_prof(q_b);
                metal_detail::dispatch("poly_flash",flash_mpp_source(),kname,a,s,
                                       {n_qtiles*uint32_t(per),uint32_t(kv),1},
                                       128u,{a.p,11,true,nullptr,mf,sf});
                return;
            }
        }
        const int g_tile=(dim==256)?1:std::min(per,4),n_gqa=(per+g_tile-1)/g_tile;
        const std::string name="poly_flash_g_"+std::to_string(dim)+"_"+std::to_string(g_tile)+"_"+(is_q8?"1":"0");
        push_attn_prof(q_b);
        metal_detail::dispatch("poly_flash",flash_mpp_source(),name.c_str(),a,s,{uint32_t(kv*n_gqa),uint32_t((rows+15)/16),1},
                               uint32_t(g_tile*32),{a.p,11,true,nullptr,mf,sf});
        return;
    }
    const int m_tile=(dim==64)?32:16;
    const int g_step=std::min(per,m_tile);
    const int n_gqa=(per+m_tile-1)/m_tile;
    const int qt=m_tile/g_step;
    const char* name=(dim==64)?(is_q8?"poly_flash_64_mma_1":"poly_flash_64_mma_0")
                              :(is_q8?"poly_flash_128_mma_1":"poly_flash_128_mma_0");
    push_attn_prof(q_b);
    metal_detail::dispatch("poly_flash_mma",flash_mma_source(),name,a,s,{uint32_t(kv*n_gqa),uint32_t((rows+qt-1)/qt),1},
                           128u,{a.p,11,true,nullptr,mf,sf});
}

namespace {
struct Nvfp4ToF16KvArgs {
    const void* k_nvfp4 = nullptr;
    const void* v_nvfp4 = nullptr;
    void*       k_out = nullptr;
    void*       v_out = nullptr;
    int64_t     k_len = 0;
    int32_t     n_kv = 0;
    int32_t     pad = 0;
};
static_assert(sizeof(Nvfp4ToF16KvArgs) == 48);

MTL::ComputePipelineState* kv_nvfp4_dequant_pipeline() noexcept {
    static MTL::ComputePipelineState* const pipe = []() -> MTL::ComputePipelineState* {
        try {
            std::string err;
            auto* p = metal_detail::pipeline(
                metal_detail::kKvNvfp4DequantLibName,
                metal_detail::kKvNvfp4DequantMslSource,
                "poly_nvfp4_to_f16_kv_128", err, /*fast_math=*/false);
            return (p != nullptr && gpu::metal::max_threads(p) >= 256u) ? p : nullptr;
        } catch (...) {
            return nullptr;
        }
    }();
    return pipe;
}
}  // namespace

bool try_attend_batch_128_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                int64_t pos, int rows, float* score, size_t score_n, float* awork,
                                float* out, int dim, int heads, int kv, float scale, void* stream) {
    if (dim != 128 || kv < 1 || heads <= 0 || (heads % kv) != 0 || rows < 1 || pos < 0 ||
        !q || !out || !k_nvfp4 || !v_nvfp4 || !gpu::metal::optimize() ||
        gpu::stream_capturing(static_cast<gpu::Stream>(stream)) ||
        ((uintptr_t(k_nvfp4) | uintptr_t(v_nvfp4)) & 7ULL) != 0ULL) {
        return false;
    }
    if (pos > int64_t(INT_MAX) - int64_t(rows)) return false;
    const uint64_t k_len = uint64_t(pos) + uint64_t(rows);
    constexpr size_t kMaxKv16Scratch = size_t(512) << 20;
    const uint64_t max_klen_by_bytes = (uint64_t(kMaxKv16Scratch) / 512ULL) / uint64_t(kv);
    if (k_len == 0 || k_len > max_klen_by_bytes) return false;
    const uint64_t kv_plane_b = ((k_len * uint64_t(kv) * 256ULL) + 255ULL) & ~uint64_t(255ULL);
    const uint64_t kv_total_b = kv_plane_b * 2ULL;
    const uint64_t total_groups = k_len * uint64_t(kv) * 8ULL;
    if (total_groups > uint64_t(UINT32_MAX - 255u) || kv_total_b > kMaxKv16Scratch) return false;

    MTL::ComputePipelineState* p_dq = kv_nvfp4_dequant_pipeline();
    if (!p_dq) return false;

    void* kv16 = flash_kv16_store().ensure(stream, size_t(kv_total_b), kMaxKv16Scratch);
    if (!kv16) return false;

    void* k16 = kv16;
    void* v16 = static_cast<uint8_t*>(kv16) + kv_plane_b;
    Nvfp4ToF16KvArgs adq;
    adq.k_nvfp4 = k_nvfp4;
    adq.v_nvfp4 = v_nvfp4;
    adq.k_out = k16;
    adq.v_out = v16;
    adq.k_len = int64_t(k_len);
    adq.n_kv = kv;

    const uint64_t nv4_plane_b = k_len * uint64_t(kv) * 72ULL;
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, 2ULL * nv4_plane_b + kv_total_b, 0);
    }
    const void* refs_dq[3] = {k_nvfp4, v_nvfp4, kv16};
    const gpu::metal::Access m_dq[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t s_dq[3] = {size_t(nv4_plane_b), size_t(nv4_plane_b), size_t(kv_total_b)};
    const uint32_t dq_grid = uint32_t((total_groups + 255ULL) / 256ULL);
    auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), p_dq, &adq, sizeof(adq),
                                   {dq_grid, 1u, 1u}, {256u, 1u, 1u}, 0,
                                   {refs_dq, 3, true, nullptr, m_dq, s_dq});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));

    attend_batch(nullptr, q, static_cast<const uint16_t*>(k16), static_cast<const uint16_t*>(v16),
                 pos, rows, score, score_n, awork, out, dim, heads, kv, scale, stream,
                 0, 0, false, Kvq8{}, Kvq8{}, nullptr, nullptr, 0);
    return true;
}

bool should_warm_attn_q8_v4(const metal_detail::MetalHwTopo& topo,
                            bool autotune, bool force_m3) noexcept {
    return autotune && !force_m3 && metal_detail::is_apple10_verified_tier(topo);
}

void warm_attention_pipelines() noexcept {
    if (metal_detail::metal_force_m3_enabled() ||
        !metal_detail::hw_topo().is_apple10 || !gpu::metal::optimize() ||
        !metal_detail::mm_backend_is_m4()) {
        return;
    }
    if (flash128_gqa_dkv_enabled()) {
        (void) flash128_gqa_dkv_ready();
    }
    if (attn_q8_mpp_flag_on()) {
        (void) attn_q8_mpp_pipelines();
        const auto& topo = metal_detail::hw_topo();
        if (should_warm_attn_q8_v4(topo,
                                   metal_detail::metal_autotune_enabled(),
                                   metal_detail::metal_force_m3_enabled())) {
            try {
                if (metal_detail::is_apple10_gen17(topo) &&
                    metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp) {
                    const bool is_pro_64g = metal_detail::is_apple10_pro_64g_tier(topo) &&
                                            !metal_detail::is_apple10_ultra_96g_tier(topo);
                    const bool v5_ok = is_pro_64g && muse_attn_q8_v5_pipes(/*allow_probe=*/true).ready;
                    if (!v5_ok && !muse_attn_q8_v4_pipes(/*allow_probe=*/true).ready) {
                        (void) attn_q8_mpp_solo_v3_pipe();
                    }
                }
            } catch (...) {
            }
        }
    }
}

void metal_flash128_gqa_dkv_set_override(int mode) noexcept {
    g_flash128_gqa_dkv_override.store(mode, std::memory_order_relaxed);
}

void metal_flash_kv16_release_stream(void* stream) noexcept {
    flash_kv16_store().release_stream(stream);
}

size_t metal_flash_kv16_allocated_bytes() noexcept {
    return flash_kv16_store().allocated_bytes();
}
}
