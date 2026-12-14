#include "strata/poly/kernels.hpp"
#include "launch.hpp"
#include "quantized.hpp"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace strata::poly {
namespace {
const std::string& recurrent_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_RECURRENT_SOURCE);
    return src;
}
bool recurrent_is_apple10() {
    static const bool a10 = [] {
        gpu::DeviceProp prop{};
        return gpu::get_device_properties(&prop, 0) == gpu::kSuccess &&
               std::string_view(prop.gcnArchName) == "apple10";
    }();
    return a10;
}
bool parse_gdn_chunk_bool(const char* raw) {
    if (!raw || !*raw) return false;
    std::string s(raw);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
    if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    throw std::runtime_error(std::string("invalid STRATA_METAL_GDN_CHUNK (expected 0/1/false/true/off/on): ") + raw);
}
int parse_gdn_chunk_jt(const char* raw) {
    if (!raw || !*raw) return recurrent_is_apple10() ? 32 : 16;
    const std::string_view sv(raw);
    if (sv == "16") return 16;
    if (sv == "32") return 32;
    throw std::runtime_error(std::string("invalid STRATA_METAL_GDN_CHUNK_JT (expected 16 or 32): ") + raw);
}
bool gdn_chunk_enabled() {
    static const bool on = parse_gdn_chunk_bool(std::getenv("STRATA_METAL_GDN_CHUNK"));
    return on;
}
int gdn_chunk_jt() {
    static const int jt = parse_gdn_chunk_jt(std::getenv("STRATA_METAL_GDN_CHUNK_JT"));
    return jt;
}
int gdn_chunk_super_rows() {
    static const int cap = [] {
        gpu::DeviceProp prop{};
        if (gpu::get_device_properties(&prop, 0) == gpu::kSuccess &&
            prop.totalGlobalMem > (size_t(32) << 30)) {
            return 1024;
        }
        return 512;
    }();
    return cap;
}
struct GdnChunkScratch {
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    std::vector<void*> retired;
    ~GdnChunkScratch() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (void* p : retired) gpu::free_device(p);
        }
    }
    // A grown scratch's old buffer is freed before the caller encodes anything with the new one.  free_device()
    // first flushes every stream's pending command buffer and waits for all submitted work (synchronize_all), so
    // nothing in flight still reads it; and an allocation a recorded graph's dispatch names stays held by that graph
    // (the runtime disposes it only when the graph lets go).  While `stream` is capturing, the old buffers stay in
    // `retired` and are freed at the next call outside a capture.  Growth happens a few times a process.
    void* ensure(size_t need, void* stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (need > bytes) {
            void* next = nullptr;
            if (gpu::malloc_device_raw(&next, need) != gpu::kSuccess) return nullptr;
            if (buf) retired.push_back(buf);
            buf = next;
            bytes = need;
        }
        if (!retired.empty() && !gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            for (void* p : retired) gpu::free_device(p);
            retired.clear();
        }
        return buf;
    }
};
GdnChunkScratch& gdn_chunk_scratch() {
    static GdnChunkScratch s;
    return s;
}
struct GdnChunkArgs {
    const void* p[9]{};
    int heads = 0, keys = 0, rows = 0, pad = 0;
};
static_assert(sizeof(GdnChunkArgs) == 88);
bool try_gdn_chunk(const std::string& source, float* qkv, float* alpha, float* beta, float* state, float* out,
                   int dim, int heads, int keys, int rows, void* s, void* snap, unsigned snaps) {
    // Opt-in WY/UT chunked GDN (FP32 simdgroup_float8x8, works on Apple9 and Apple10).
    if (!gdn_chunk_enabled() || !gpu::metal::optimize() || dim != 128 || rows < 32 || (snap && snaps)) return false;
    const int super_rows = gdn_chunk_super_rows();
    const int max_chunk = std::min(rows, super_rows);
    const size_t max_nc = size_t((max_chunk + 31) / 32);
    const size_t uw_bytes = 4ULL * size_t(heads) * max_nc * 32ULL * 128ULL;
    const size_t lgo_bytes = ((4ULL * size_t(heads) * max_nc * 32ULL) + 255ULL) & ~255ULL;
    const size_t mo_bytes = 4ULL * size_t(heads) * max_nc * 32ULL * 32ULL;
    const size_t total_bytes = uw_bytes * 2ULL + lgo_bytes + mo_bytes;
    uint8_t* base = static_cast<uint8_t*>(gdn_chunk_scratch().ensure(total_bytes, s));
    if (!base) return false;
    float* u_buf = reinterpret_cast<float*>(base);
    float* w_buf = reinterpret_cast<float*>(base + uw_bytes);
    float* lgo_buf = reinterpret_cast<float*>(base + 2ULL * uw_bytes);
    float* mo_buf = reinterpret_cast<float*>(base + 2ULL * uw_bytes + lgo_bytes);

    const size_t row_n = size_t(2 * keys + heads) * 128ULL;
    const size_t inner = size_t(heads) * 128ULL;
    const size_t state_b = 4ULL * size_t(heads) * 128ULL * 128ULL;
    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);
    const int jt = gdn_chunk_jt();
    const char* cstate_k = (jt == 16) ? "poly_gdn_cstate_16" : "poly_gdn_cstate_32";
    const uint32_t ntg_h = uint32_t(128 / jt);

    for (int r0 = 0; r0 < rows; r0 += super_rows) {
        const int chunk = std::min(super_rows, rows - r0);
        const uint32_t nc = uint32_t((chunk + 31) / 32);
        const size_t qkv_b = 4ULL * size_t(chunk) * row_n;
        const size_t gate_b = 4ULL * size_t(chunk) * size_t(heads);
        const size_t out_b = 4ULL * size_t(chunk) * inner;
        const size_t cur_uw_b = 4ULL * size_t(heads) * size_t(nc) * 32ULL * 128ULL;
        const size_t cur_lgo_b = 4ULL * size_t(heads) * size_t(nc) * 32ULL;
        const size_t cur_mo_b = 4ULL * size_t(heads) * size_t(nc) * 32ULL * 32ULL;

        GdnChunkArgs ca{};
        ca.p[0] = qkv + size_t(r0) * row_n;
        ca.p[1] = alpha + size_t(r0) * size_t(heads);
        ca.p[2] = beta + size_t(r0) * size_t(heads);
        ca.p[3] = state;
        ca.p[4] = out + size_t(r0) * inner;
        ca.p[5] = u_buf;
        ca.p[6] = w_buf;
        ca.p[7] = lgo_buf;
        ca.p[8] = mo_buf;
        ca.heads = heads;
        ca.keys = keys;
        ca.rows = chunk;

        if (prof) {
            const uint64_t b = qkv_b + 2ULL * gate_b + 2ULL * cur_uw_b + cur_lgo_b + cur_mo_b;
            const uint64_t fl = uint64_t(heads) * uint64_t(nc) * (2ULL * 32ULL * 32ULL * 128ULL + 32ULL * 32ULL * 256ULL);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, b, fl});
        }
        {
            const void* rp[7] = {ca.p[0], ca.p[1], ca.p[2], ca.p[5], ca.p[6], ca.p[7], ca.p[8]};
            const gpu::metal::Access mp[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W
            };
            const size_t sp[7] = {qkv_b, gate_b, gate_b, cur_uw_b, cur_uw_b, cur_lgo_b, cur_mo_b};
            metal_detail::dispatch("poly_recurrent", source, "poly_gdn_cprep", ca, s,
                                   {uint32_t(heads), nc, 1}, 128u, {rp, 7, true, nullptr, mp, sp});
        }

        if (prof) {
            const uint64_t b = qkv_b + 2ULL * state_b + out_b + 2ULL * cur_uw_b + cur_lgo_b + cur_mo_b;
            const uint64_t fl = 6ULL * uint64_t(chunk) * uint64_t(heads) * 128ULL * 128ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, b, fl});
        }
        {
            const void* rs[7] = {ca.p[0], ca.p[3], ca.p[4], ca.p[5], ca.p[6], ca.p[7], ca.p[8]};
            const gpu::metal::Access ms[7] = {
                gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R
            };
            const size_t ss[7] = {qkv_b, state_b, out_b, cur_uw_b, cur_uw_b, cur_lgo_b, cur_mo_b};
            metal_detail::dispatch("poly_recurrent", source, cstate_k, ca, s,
                                   {uint32_t(heads) * ntg_h, 1, 1}, 128u, {rs, 7, true, nullptr, ms, ss});
        }
    }
    return true;
}
void gdn_step_impl(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
                   const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
                   void* snap,size_t stride,unsigned snaps,bool sigmoid_gate,int snap_fmt,uint32_t* snap_ovf) {
    if(dim<=0 || dim>256 || dim%32 || keys<=0 || heads%keys) throw std::invalid_argument("Metal GDN shape");
    if(rows<=0) return;
    void* ovf = (snap && snaps && snap_fmt == 1) ? static_cast<void*>(snap_ovf) : nullptr;
    struct Args { const void* p[11]; uint64_t stride; int dim,heads,keys,rows; float eps; unsigned snaps; int snap_fmt, pad; }
        args{{qkv,alpha,beta,dt,a,state,z,norm,out,snap,ovf},stride,dim,heads,keys,rows,eps,snaps,snap_fmt,0};
    static_assert(sizeof(Args)==128);
    const auto& source = recurrent_source();
    static const std::string dev_name=[] {
        gpu::DeviceProp prop{};
        if(gpu::get_device_properties(&prop,0)==gpu::kSuccess) return std::string(prop.name);
        return std::string();
    }();
    static const char* scan_128=[] {
        if(const char* e=std::getenv("STRATA_METAL_POLY_GDN_TB")) {
            const int tb=std::atoi(e);
            if(tb==8) return "poly_gdn_scan_128_tb8";
            if(tb==4) return "poly_gdn_scan_128_tb4";
            if(tb==16) return "poly_gdn_scan_128";
        }
        if(dev_name=="Apple M5 Ultra") return "poly_gdn_scan_128_tb8";
        return "poly_gdn_scan_128";
    }();
    const size_t qkv_b=4ULL*size_t(rows)*size_t(2*keys+heads)*size_t(dim);
    const size_t gate_b=4ULL*size_t(rows)*size_t(heads);
    const size_t head_b=4ULL*size_t(heads);
    const size_t state_b=4ULL*size_t(heads)*size_t(dim)*size_t(dim);
    const size_t out_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const size_t norm_b=4ULL*size_t(dim);
    auto run=[&](const char* kernel,uint32_t groups,uint32_t threads,const gpu::metal::Resources& res) {
        metal_detail::dispatch("poly_recurrent",source,kernel,args,s,{groups,1,1},threads,res);
    };
    const bool prof=__builtin_expect(gpu::metal::prof_level()>0,0);
    if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,4ULL*uint64_t(rows)*keys*dim*3ULL,4ULL*uint64_t(rows)*keys*dim});
    {
        const void* r[1]={qkv};
        const gpu::metal::Access m[1]={gpu::metal::Access::RW};
        const size_t sz[1]={qkv_b};
        run("poly_gdn_norm",rows*keys,32,{r,1,true,nullptr,m,sz});
    }
    if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,16ULL*uint64_t(rows)*heads,8ULL*uint64_t(rows)*heads});
    {
        const void* r[4]={alpha,beta,dt,a};
        const gpu::metal::Access m[4]={gpu::metal::Access::RW,gpu::metal::Access::RW,gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t sz[4]={gate_b,gate_b,head_b,head_b};
        run("poly_gdn_gates",(rows*heads+31)/32,32,{r,4,true,nullptr,m,sz});
    }
    // a prompt batch: WY/UT chunked GDN when STRATA_METAL_GDN_CHUNK=1 (dim==128, rows>=32, no snapshots);
    // otherwise a lane to each state column and SIMD groups to its rows (poly_gdn_scan), or a SIMD group per column
    if (!try_gdn_chunk(source, qkv, alpha, beta, state, out, dim, heads, keys, rows, s, snap, snaps)) {
        if(prof) {
            const uint64_t b=4ULL*(uint64_t(heads)*dim*dim*2ULL+uint64_t(rows)*(2ULL*keys*dim+2ULL*heads*dim));
            const uint64_t fl=6ULL*uint64_t(rows)*heads*dim*dim;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,b,fl});
        }
        const void* r[7]={qkv,alpha,beta,state,out,snap,ovf};
        const gpu::metal::Access m[7]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                       gpu::metal::Access::RW,gpu::metal::Access::W,gpu::metal::Access::W,
                                       gpu::metal::Access::RW};
        const size_t sz[7]={qkv_b,gate_b,gate_b,state_b,out_b,0,ovf?4ULL:0ULL};
        const gpu::metal::Resources scan_res{r,ovf?7u:(snap?6u:5u),true,nullptr,m,sz};
        if(rows>=8 && dim==128) run(scan_128,heads*dim/32,128,scan_res);
        else if(rows>=8 && dim==64) run("poly_gdn_scan_64",heads*dim/32,64,scan_res);
        else run("poly_gdn_state",heads*dim,32,scan_res);
    }
    if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,12ULL*uint64_t(rows)*heads*dim,4ULL*uint64_t(rows)*heads*dim});
    {
        const void* r[3]={z,norm,out};
        const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW};
        const size_t sz[3]={out_b,norm_b,out_b};
        run(sigmoid_gate?"poly_gdn_out_sigmoid":"poly_gdn_out",rows*heads,32,{r,3,true,nullptr,m,sz});
    }
}
}
namespace metal_detail {
void warm_gdn_chunk_pipelines() {
    if (!gdn_chunk_enabled()) return;
    const auto& src = recurrent_source();
    std::string err;
    gpu::metal::pipeline("poly_recurrent", src.c_str(), "poly_gdn_cprep", err);
    gpu::metal::pipeline("poly_recurrent", src.c_str(),
                         gdn_chunk_jt() == 16 ? "poly_gdn_cstate_16" : "poly_gdn_cstate_32", err);
}
}
void gdn_chunk_validate_env() {
    (void) parse_gdn_chunk_bool(std::getenv("STRATA_METAL_GDN_CHUNK"));
    (void) parse_gdn_chunk_jt(std::getenv("STRATA_METAL_GDN_CHUNK_JT"));
}
void gdn_step(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
              const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
              void* snap,size_t stride,unsigned snaps,int snap_fmt,uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,snap,stride,snaps,false,snap_fmt,snap_ovf);
}
void gdn_step_sigmoid(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
                      const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
                      void* snap,size_t stride,unsigned snaps,int snap_fmt,uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,snap,stride,snaps,true,snap_fmt,snap_ovf);
}
void gdn_step_seqs_sigmoid(float* qkv,float* alpha,float* beta,const float* dt,const float* a,const SeqStates& seqs,
                           const float* z,const float* norm,float* out,int dim,int heads,int keys,int rows,
                           float eps,void* s) {
    if(seqs.n<1 || seqs.n>SeqStates::kMax) throw std::invalid_argument("gdn_step_seqs_sigmoid: 1 to 32 sequences");
    if(rows<=0) return;
    const size_t row_n=size_t(2*keys+heads)*size_t(dim),inner=size_t(heads)*size_t(dim);
    for(int k=0;k<seqs.n;++k) {
        const size_t f=size_t(seqs.first[k]);
        gdn_step_impl(qkv+f*row_n,alpha+f*size_t(heads),beta+f*size_t(heads),dt,a,seqs.state[k],z+f*inner,norm,
                      out+f*inner,dim,heads,keys,seqs.rows[k],eps,s,seqs.snap[k],0,seqs.snap[k]?1u:0u,true,
                      seqs.snap_fmt,seqs.snap_ovf);
    }
}
}
