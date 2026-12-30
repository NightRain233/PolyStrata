#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Args {
    device void* p[11]; long pos;
    int dim,heads,kv,rows,window,ring,whole,stride,rot,sections,kind;
    float scale,eps;
    int pfx_len;
};
static_assert(sizeof(Args)==152);
kernel void poly_store(constant Args& a [[buffer(0)]],uint i [[thread_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    if(i>=uint(a.dim)*a.rows) return;
    long pos=(a.p[3]?*static_cast<device long*>(a.p[3]):a.pos)+long(i/a.dim);
    if(a.pfx_len>0) {
        if(pos<long(a.pfx_len)) return;
        pos-=long(a.pfx_len);
    }
    if(a.ring) pos%=a.ring;
    ulong j=ulong(pos)*a.dim+i%a.dim;
    float x=static_cast<device float*>(a.p[0])[i];
    if(!a.kind) static_cast<device half*>(a.p[1])[j]=half(x);
    else {
        float d=simd_max(abs(x))/127.0f;
        static_cast<device char*>(a.p[1])[j]=char(d?round(x/d):0);
        if(!lane) static_cast<device half*>(a.p[2])[j/32]=half(d);
    }
}
kernel void poly_store_q4(constant Args& a [[buffer(0)]],uint gb [[thread_position_in_grid]]) {
    const int nb=a.dim/32;
    if(int(gb)>=nb*a.rows) return;
    const int trow=int(gb)/nb,blk=int(gb)%nb;
    long row=(a.p[3]?*static_cast<device const long*>(a.p[3]):a.pos)+trow;
    if(a.ring>0) row%=a.ring;
    device const float* xr=static_cast<device const float*>(a.p[0])+ulong(trow)*a.dim+blk*32;
    float amax=0.0f,mval=0.0f;
    for(int j=0;j<32;++j) {
        const float v=xr[j],av=abs(v);
        if(av>amax || (av==amax && v>mval)) { amax=av; mval=v; }
    }
    const float d=mval/-8.0f,id=d!=0.0f?1.0f/d:0.0f;
    device uchar* dst=static_cast<device uchar*>(a.p[1])+(ulong(row)*nb+blk)*18;
    *reinterpret_cast<device half*>(dst)=half(d);
    for(int j=0;j<16;++j) {
        const int q0=int(trunc(xr[j]*id+8.5f)),q1=int(trunc(xr[j+16]*id+8.5f));
        dst[2+j]=uchar(clamp(q0,0,15)|(clamp(q1,0,15)<<4));
    }
}
kernel void poly_dequant_q4_to_q8(constant Args& a [[buffer(0)]],uint gb [[thread_position_in_grid]]) {
    const int nb=a.dim/32;
    if(int(gb)>=nb*a.rows) return;
    const int trow=int(gb)/nb,blk=int(gb)%nb;
    const long row=a.p[3]?(*static_cast<device const long*>(a.p[3])+trow):long(trow);
    device const uchar* b=static_cast<device const uchar*>(a.p[0])+(ulong(row)*nb+blk)*18;
    static_cast<device half*>(a.p[2])[ulong(row)*nb+blk]=*reinterpret_cast<device const half*>(b);
    device char* cr=static_cast<device char*>(a.p[1])+ulong(row)*a.dim+blk*32;
    for(int j=0;j<16;++j) {
        const uchar byte=b[2+j];
        cr[j]=char(int(byte&0x0Fu)-8);
        cr[j+16]=char(int(byte>>4)-8);
    }
}
kernel void poly_merge_attn_piece(constant Args& a [[buffer(0)]],uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],uint nt [[threads_per_threadgroup]]) {
    device float* acc_out=static_cast<device float*>(a.p[0]);
    device float* acc_ml=static_cast<device float*>(a.p[1]);
    device const float* piece_out=static_cast<device const float*>(a.p[2]);
    device const float* piece_ml=static_cast<device const float*>(a.p[3]);
    const float m0=acc_ml[2*ulong(row)+0],s0=acc_ml[2*ulong(row)+1];
    const float m1=piece_ml[2*ulong(row)+0],s1=piece_ml[2*ulong(row)+1];
    if(s1<=0.0f || m1==-INFINITY) return;
    threadgroup_barrier(mem_flags::mem_device);
    if(s0<=0.0f || m0==-INFINITY) {
        for(int i=int(tid);i<a.dim;i+=int(nt)) acc_out[ulong(row)*a.dim+i]=piece_out[ulong(row)*a.dim+i];
        if(tid==0) { acc_ml[2*ulong(row)+0]=m1; acc_ml[2*ulong(row)+1]=s1; }
        return;
    }
    const float mx=max(m0,m1),w0=s0*exp(m0-mx),w1=s1*exp(m1-mx),s=w0+w1;
    for(int i=int(tid);i<a.dim;i+=int(nt))
        acc_out[ulong(row)*a.dim+i]=s>0.0f?(w0*acc_out[ulong(row)*a.dim+i]+w1*piece_out[ulong(row)*a.dim+i])/s:0.0f;
    if(tid==0) { acc_ml[2*ulong(row)+0]=mx; acc_ml[2*ulong(row)+1]=s; }
}
kernel void poly_rope(constant Args& a [[buffer(0)]],uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    device const float* x=static_cast<device float*>(a.p[0])+ulong(head)*a.stride;
    device const float* w=static_cast<device float*>(a.p[1]);
    device float* y=static_cast<device float*>(a.p[2])+ulong(head)*a.dim;
    float values[32];
    // a.eps < 0 skips per-head RMSNorm; a.rot < 0 rotates adjacent pairs (2j, 2j+1) (LLAMA_ROPE_TYPE_NORM).
    float inv=1.0f;
    if(a.eps>=0.0f) {
        float sum=0;
        for(int i=lane;i<a.dim;i+=32) { float v=x[i];sum+=v*v; }
        inv=rsqrt(simd_sum(sum)/a.dim+a.eps);
    }
    const bool norm_pair=a.rot<0;
    const int rot=norm_pair?-a.rot:a.rot;
    const int token=int(head)/a.heads,half_rot=rot/2;
    long own=(a.p[5]?(a.kind?static_cast<device long*>(a.p[5])[2*token]:(*static_cast<device long*>(a.p[5])+token)):(a.pos+token));
    for(int i=lane;i<a.dim;i+=32) {
        float value=x[i]*inv*(w?w[i]:1.0f);
        if(i<rot) {
            const int j=norm_pair?(i>>1):(i%half_rot);
            const bool first=norm_pair?((i&1)==0):(i<half_rot);
            const int i0=norm_pair?(2*j):j;
            const int i1=norm_pair?(2*j+1):(j+half_rot);
            float position=a.p[4]?float(static_cast<device int*>(a.p[4])[token*3+(j%a.sections)%3]):float(own);
            float theta=position*pow(a.scale,float(j));
            if(a.p[3]) theta/=static_cast<device float*>(a.p[3])[j];
            float x0=x[i0]*inv*(w?w[i0]:1.0f),x1=x[i1]*inv*(w?w[i1]:1.0f);
            value=first?x0*cos(theta)-x1*sin(theta):x0*sin(theta)+x1*cos(theta);
        }
        values[i/32]=value;
    }
    threadgroup_barrier(mem_flags::mem_device); // x and y may alias
    for(int i=lane;i<a.dim;i+=32) y[i]=values[i/32];
}
inline float cache_value(device void* raw,device void* codes,device void* scales,ulong at) {
    return codes?float(static_cast<device char*>(codes)[at])*float(static_cast<device half*>(scales)[at/32]):float(static_cast<device half*>(raw)[at]);
}
// One threadgroup per (kv head * gqa_tile, token, split), grouping up to G_MAX query heads in VGPRs so K and V are
// read & dequantized once across G_MAX query heads.
template<int PER,int G_MAX>
kernel void poly_attention(constant Args& a [[buffer(0)]],threadgroup float* part [[threadgroup(0)]],
                           uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],uint groups [[simdgroups_per_threadgroup]]) {
    const int per_kv=a.heads/a.kv,n_gqa=(per_kv+G_MAX-1)/G_MAX;
    const int kh=int(group.x)/n_gqa,gt=int(group.x)%n_gqa,hp0=gt*G_MAX,nh_tile=min(G_MAX,per_kv-hp0);
    const int t=int(group.y);
    const ulong head0=ulong(t)*a.heads+ulong(kh*per_kv+hp0);
    long start=a.p[4]?*static_cast<device long*>(a.p[4]):a.pos,own=start+t;
    long lo=a.window>0?max(0L,own-a.window+1):0,hi=a.whole?start+a.rows-1:own;
    const int splits=max(a.stride,1);
    if(splits>1) {
        const long span=max((hi-lo+splits)/splits,32L),first=lo+long(group.z)*span;
        hi=min(hi,first+span-1);lo=first;
        if(lo>hi) {
            if(sg==0 && lane==0) {
                for(int hp=0;hp<nh_tile;++hp) {
                    device float* run=static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(a.dim+2);
                    run[0]=-INFINITY;run[1]=0.0f;
                }
            }
            return;
        }
    }
    const long per=splits>1?8:128;
    const uint used=uint(clamp((hi-lo+per)/per,1L,long(groups)));
    if(used==1 && sg) return;
    const bool is_q8=(a.p[5]!=nullptr);
    device const half* k16=static_cast<device const half*>(a.p[1]);
    device const half* v16=static_cast<device const half*>(a.p[2]);
    device const char* kc=static_cast<device const char*>(a.p[5]);
    device const half* ks=static_cast<device const half*>(a.p[6]);
    device const char* vc=static_cast<device const char*>(a.p[7]);
    device const half* vs=static_cast<device const half*>(a.p[8]);
    if(G_MAX==1) {
        float acc[PER],query[PER];
        float maximum=-INFINITY,denom=0.0f;
        device const float* q=static_cast<device float*>(a.p[0])+head0*a.dim;
        for(int d=lane;d<a.dim;d+=32) { query[d/32]=q[d]; acc[d/32]=0.0f; }
        for(long p=lo+long(sg);sg<used && p<=hi;p+=long(used)) {
            const ulong offset=(ulong(a.ring?p%a.ring:p)*a.kv+kh)*a.dim;
            float dot=0.0f;
            if(is_q8) {
                for(int d=lane;d<a.dim;d+=32) {
                    const ulong at=offset+d;
                    dot=fma(query[d/32],float(kc[at])*float(ks[at>>5]),dot);
                }
            } else {
                for(int d=lane;d<a.dim;d+=32) dot=fma(query[d/32],float(k16[offset+d]),dot);
            }
            dot=simd_sum(dot)*a.scale;
            const float next=max(maximum,dot);
            const float kp=exp(maximum-next),wt=exp(dot-next);
            denom=denom*kp+wt;maximum=next;
            if(is_q8) {
                for(int d=lane;d<a.dim;d+=32) {
                    const ulong at=offset+d;
                    acc[d/32]=fma(wt,float(vc[at])*float(vs[at>>5]),acc[d/32]*kp);
                }
            } else {
                for(int d=lane;d<a.dim;d+=32) acc[d/32]=fma(wt,float(v16[offset+d]),acc[d/32]*kp);
            }
        }
        if(used==1) {
            if(splits>1) {
                device float* run=static_cast<device float*>(a.p[9])+(head0*splits+group.z)*(a.dim+2);
                if(!lane) { run[0]=denom>0.0f?maximum:-INFINITY;run[1]=denom; }
                for(int d=lane;d<a.dim;d+=32) run[2+d]=acc[d/32];
            } else {
                device float* out=static_cast<device float*>(a.p[3])+head0*a.dim;
                const float inv_d=denom>0.0f?1.0f/denom:0.0f;
                for(int d=lane;d<a.dim;d+=32) out[d]=acc[d/32]*inv_d;
                if(a.p[10] && !lane) {
                    device float* ml=static_cast<device float*>(a.p[10])+2*head0;
                    ml[0]=denom>0.0f?maximum:-INFINITY;ml[1]=denom;
                }
            }
            return;
        }
        threadgroup float* m=part;
        threadgroup float* l=part+used;
        threadgroup float* v=part+2*used;
        if(sg<used) {
            if(lane==0) { m[sg]=maximum;l[sg]=denom; }
            for(int d=lane;d<a.dim;d+=32) v[ulong(sg)*a.dim+d]=acc[d/32];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0) {
            float top=-INFINITY,total=0.0f;
            float w[16];
            for(uint g=0;g<used;++g) top=max(top,m[g]);
            for(uint g=0;g<used;++g) { w[g]=l[g]>0.0f?exp(m[g]-top):0.0f; total+=l[g]*w[g]; }
            device float* run=splits>1?static_cast<device float*>(a.p[9])+(head0*splits+group.z)*(a.dim+2):nullptr;
            device float* out=static_cast<device float*>(a.p[3])+head0*a.dim;
            if(run && !lane) { run[0]=total>0.0f?top:-INFINITY;run[1]=total; }
            else if(!run && a.p[10] && !lane) {
                device float* ml=static_cast<device float*>(a.p[10])+2*head0;
                ml[0]=total>0.0f?top:-INFINITY;ml[1]=total;
            }
            const float inv_t=total>0.0f?1.0f/total:0.0f;
            for(int d=lane;d<a.dim;d+=32) {
                float sum=0.0f;
                for(uint g=0;g<used;++g) sum=fma(v[ulong(g)*a.dim+d],w[g],sum);
                if(run) run[2+d]=sum;
                else out[d]=sum*inv_t;
            }
        }
        return;
    }
    float acc[G_MAX][PER],query[G_MAX][PER],maximum[G_MAX],denom[G_MAX];
    for(int hp=0;hp<G_MAX;++hp) {
        maximum[hp]=-INFINITY;denom[hp]=0.0f;
        for(int k=0;k<PER;++k) acc[hp][k]=0.0f;
        if(hp<nh_tile) {
            device const float* q=static_cast<device float*>(a.p[0])+(head0+hp)*a.dim;
            for(int d=lane;d<a.dim;d+=32) query[hp][d/32]=q[d];
        } else {
            for(int k=0;k<PER;++k) query[hp][k]=0.0f;
        }
    }
    for(long p=lo+long(sg);sg<used && p<=hi;p+=long(used)) {
        ulong offset=(ulong(a.ring?p%a.ring:p)*a.kv+kh)*a.dim;
        float kv_reg[PER];
        if(is_q8) {
            for(int d=lane;d<a.dim;d+=32) { const ulong at=offset+d; kv_reg[d/32]=float(kc[at])*float(ks[at>>5]); }
        } else {
            for(int d=lane;d<a.dim;d+=32) kv_reg[d/32]=float(k16[offset+d]);
        }
        float keep[G_MAX],weight[G_MAX];
        for(int hp=0;hp<nh_tile;++hp) {
            float dot=0;
            for(int d=lane;d<a.dim;d+=32) dot=fma(query[hp][d/32],kv_reg[d/32],dot);
            dot=simd_sum(dot)*a.scale;
            float next=max(maximum[hp],dot);
            keep[hp]=exp(maximum[hp]-next);weight[hp]=exp(dot-next);
            denom[hp]=denom[hp]*keep[hp]+weight[hp];maximum[hp]=next;
        }
        if(is_q8) {
            for(int d=lane;d<a.dim;d+=32) { const ulong at=offset+d; kv_reg[d/32]=float(vc[at])*float(vs[at>>5]); }
        } else {
            for(int d=lane;d<a.dim;d+=32) kv_reg[d/32]=float(v16[offset+d]);
        }
        for(int hp=0;hp<nh_tile;++hp) {
            const float kp=keep[hp],wt=weight[hp];
            for(int d=lane;d<a.dim;d+=32) acc[hp][d/32]=fma(wt,kv_reg[d/32],acc[hp][d/32]*kp);
        }
    }
    if(used==1) {
        for(int hp=0;hp<nh_tile;++hp) {
            if(splits>1) {
                device float* run=static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(a.dim+2);
                if(!lane) { run[0]=denom[hp]>0.0f?maximum[hp]:-INFINITY;run[1]=denom[hp]; }
                for(int d=lane;d<a.dim;d+=32) run[2+d]=acc[hp][d/32];
            } else {
                device float* out=static_cast<device float*>(a.p[3])+(head0+hp)*a.dim;
                const float inv_d=denom[hp]>0.0f?1.0f/denom[hp]:0.0f;
                for(int d=lane;d<a.dim;d+=32) out[d]=acc[hp][d/32]*inv_d;
                if(a.p[10] && !lane) {
                    device float* ml=static_cast<device float*>(a.p[10])+2*(head0+hp);
                    ml[0]=denom[hp]>0.0f?maximum[hp]:-INFINITY;ml[1]=denom[hp];
                }
            }
        }
        return;
    }
    threadgroup float* m=part;
    threadgroup float* l=part+nh_tile*used;
    threadgroup float* v=part+2*nh_tile*used;
    if(sg<used) {
        for(int hp=0;hp<nh_tile;++hp) {
            if(lane==0) { m[ulong(hp)*used+sg]=maximum[hp];l[ulong(hp)*used+sg]=denom[hp]; }
            for(int d=lane;d<a.dim;d+=32) v[(ulong(hp)*used+sg)*a.dim+d]=acc[hp][d/32];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int hp=int(sg);hp<nh_tile;hp+=int(groups)) {
        float top=-INFINITY,total=0;
        for(uint g=0;g<used;++g) top=max(top,m[ulong(hp)*used+g]);
        for(uint g=0;g<used;++g) {
            const float lg=l[ulong(hp)*used+g];
            if(lg>0.0f) total+=lg*exp(m[ulong(hp)*used+g]-top);
        }
        device float* run=splits>1?static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(a.dim+2):nullptr;
        device float* out=static_cast<device float*>(a.p[3])+(head0+hp)*a.dim;
        if(run && !lane) { run[0]=total>0.0f?top:-INFINITY;run[1]=total; }
        else if(!run && a.p[10] && !lane) {
            device float* ml=static_cast<device float*>(a.p[10])+2*(head0+hp);
            ml[0]=total>0.0f?top:-INFINITY;ml[1]=total;
        }
        const float inv_t=total>0.0f?1.0f/total:0.0f;
        for(int d=lane;d<a.dim;d+=32) {
            float sum=0;
            for(uint g=0;g<used;++g) {
                const float lg=l[ulong(hp)*used+g];
                if(lg>0.0f) sum+=v[(ulong(hp)*used+g)*a.dim+d]*exp(m[ulong(hp)*used+g]-top);
            }
            if(run) run[2+d]=sum;
            else out[d]=sum*inv_t;
        }
    }
}
// The splits' runs of a head and token (poly_attention with stride splits) into its output; an empty run has a
// maximum of -infinity and adds nothing.  grid (heads, rows), 32 threads.
kernel void poly_attention_join(constant Args& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const int h=group.x,t=group.y,splits=a.stride,n=a.dim+2;
    device const float* run=static_cast<device float*>(a.p[9])+(ulong(t)*a.heads+h)*splits*n;
    device float* out=static_cast<device float*>(a.p[3])+(ulong(t)*a.heads+h)*a.dim;
    float top=-INFINITY,total=0;
    float w[64];
    for(int s=0;s<splits;++s) top=max(top,run[s*n]);
    for(int s=0;s<splits;++s) {
        const float den=run[s*n+1];
        const float ws=den>0?exp(run[s*n]-top):0.0f;
        w[s]=ws;
        total+=den*ws;
    }
    if(a.p[10] && !lane) {
        device float* ml=static_cast<device float*>(a.p[10])+2*(ulong(t)*a.heads+h);
        ml[0]=total>0.0f?top:-INFINITY;ml[1]=total;
    }
    const float inv_total=total>0.0f?1.0f/total:0.0f;
    for(int d=lane;d<a.dim;d+=32) {
        float sum=0;
        for(int s=0;s<splits;++s) if(w[s]!=0.0f) sum+=run[s*n+2+d]*w[s];
        out[d]=sum*inv_total;
    }
}
template [[host_name("poly_attention")]] kernel decltype(poly_attention<32,1>) poly_attention<32,1>;
template [[host_name("poly_attention_128")]] kernel decltype(poly_attention<4,4>) poly_attention<4,4>;
template [[host_name("poly_attention_256")]] kernel decltype(poly_attention<8,1>) poly_attention<8,1>;

// Legacy vectorized 64-bit coalesced uint2 + single-scale Q8_0 GQA-4 attention for dim == 256.
// Kept intact for STRATA_METAL_ATTN256_FAST=0 rollback parity and A/B benchmarking.
kernel void poly_attention_256_q8_g4_legacy(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                            uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float sq[4][256];
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + 3) / 4;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * 4;
    const int nh_tile = min(4, per_kv - hp0);
    const int t = int(group.y);
    const ulong head0 = ulong(t) * ulong(a.heads) + ulong(kh * per_kv + hp0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;
    const long own = start + t;
    long lo = a.window > 0 ? max(0L, own - a.window + 1) : 0;
    long hi = a.whole ? start + a.rows - 1 : own;
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + splits) / splits, 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int hp = 0; hp < nh_tile; ++hp) {
                    device float* run = static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                    run[0] = -INFINITY;
                    run[1] = 0.0f;
                }
            }
            return;
        }
    }
    const long per = splits > 1 ? 8 : 128;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    const uint tid = sg * 32u + lane;
    const uint nthreads = groups * 32u;
    for (int i = int(tid); i < nh_tile * 256; i += int(nthreads)) {
        sq[i >> 8][i & 255] = static_cast<device const float*>(a.p[0])[head0 * 256ul + ulong(i)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (used == 1u && sg != 0u) return;

    device const char* kc = static_cast<device const char*>(a.p[5]);
    device const half* ks = static_cast<device const half*>(a.p[6]);
    device const char* vc = static_cast<device const char*>(a.p[7]);
    device const half* vs = static_cast<device const half*>(a.p[8]);

    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;
    float4 q0[4], q1[4];
    float4 acc0[4], acc1[4];
    float maximum[4], denom[4];
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 4; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        acc1[hp] = float4(0.0f);
        if (hp < nh_tile) {
            q0[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0]);
            q1[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0 + 4u]);
        } else {
            q0[hp] = float4(0.0f);
            q1[hp] = float4(0.0f);
        }
    }

    for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
        const ulong row_kv = ulong(a.ring ? p % a.ring : p) * ulong(a.kv) + ulong(kh);
        const ulong off_c = row_kv * 256ul + ulong(d0);
        const ulong off_s = row_kv * 8ul + ulong(sb);
        const uint2 kw = *reinterpret_cast<device const uint2*>(kc + off_c);
        const float ksc = float(ks[off_s]);
        const float4 k0 = float4(as_type<char4>(kw.x)) * ksc;
        const float4 k1 = float4(as_type<char4>(kw.y)) * ksc;

        float keep[4], weight[4];
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float s = simd_sum(dot(q0[hp], k0) + dot(q1[hp], k1)) * a.scale;
            const float next = max(maximum[hp], s);
            keep[hp] = exp(maximum[hp] - next);
            weight[hp] = exp(s - next);
            denom[hp] = fma(denom[hp], keep[hp], weight[hp]);
            maximum[hp] = next;
        }

        const uint2 vw = *reinterpret_cast<device const uint2*>(vc + off_c);
        const float vsc = float(vs[off_s]);
        const float4 v0 = float4(as_type<char4>(vw.x)) * vsc;
        const float4 v1 = float4(as_type<char4>(vw.y)) * vsc;
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float kp = keep[hp], wt = weight[hp];
            acc0[hp] = fma(float4(wt), v0, acc0[hp] * kp);
            acc1[hp] = fma(float4(wt), v1, acc1[hp] * kp);
        }
    }

    if (used == 1u) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            if (splits > 1) {
                device float* run = static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                if (lane == 0u) { run[0] = denom[hp] > 0.0f ? maximum[hp] : -INFINITY; run[1] = denom[hp]; }
                *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(acc0[hp]);
                *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(acc1[hp]);
            } else {
                device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 256ul;
                const float inv_d = denom[hp] > 0.0f ? 1.0f / denom[hp] : 0.0f;
                *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(acc0[hp] * inv_d);
                *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(acc1[hp] * inv_d);
                if (a.p[10] && lane == 0u) {
                    device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
                    ml[0] = denom[hp] > 0.0f ? maximum[hp] : -INFINITY;
                    ml[1] = denom[hp];
                }
            }
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[hp]; l[ulong(hp) * used + sg] = denom[hp]; }
            threadgroup float* vp = v + (ulong(hp) * used + sg) * 256ul;
            *reinterpret_cast<threadgroup float4*>(vp + d0)      = acc0[hp];
            *reinterpret_cast<threadgroup float4*>(vp + d0 + 4u) = acc1[hp];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        float w[16];
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        for (uint g = 0u; g < used; ++g) {
            const float lg = l[ulong(hp) * used + g];
            w[g] = lg > 0.0f ? exp(m[ulong(hp) * used + g] - top) : 0.0f;
            total += lg * w[g];
        }
        device float* run = splits > 1 ? (static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul) : nullptr;
        device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 256ul;
        if (run && lane == 0u) { run[0] = total > 0.0f ? top : -INFINITY; run[1] = total; }
        else if (!run && a.p[10] && lane == 0u) {
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
            ml[0] = total > 0.0f ? top : -INFINITY;
            ml[1] = total;
        }
        const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (uint g = 0u; g < used; ++g) {
            if (w[g] != 0.0f) {
                threadgroup const float* vp = v + (ulong(hp) * used + g) * 256ul;
                s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0),      w[g], s0);
                s1 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0 + 4u), w[g], s1);
            }
        }
        if (run) {
            *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(s0);
            *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(s1);
        } else {
            *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(s0 * inv_t);
            *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(s1 * inv_t);
        }
    }
}

// Coalesced KV load + dequant for dim == 128 (Q8_0: 32-bit uint + half scale; FP16: 64-bit uint2).
// Reads base pointers directly from constant Args& so they stay in uniform/constant registers (zero VGPR cost).
template <bool IS_Q8>
inline void poly_attn128_load_kv(ulong row_kv, uint d0, uint sb, constant Args& a,
                                 thread float4& k0, thread float4& v0) {
    if (IS_Q8) {
        const ulong off_c = row_kv * 128ul + ulong(d0);
        const ulong off_s = row_kv * 4ul + ulong(sb);
        const uint kw = *reinterpret_cast<device const uint*>(static_cast<device const char*>(a.p[5]) + off_c);
        const float ksc = float(static_cast<device const half*>(a.p[6])[off_s]);
        const uint vw = *reinterpret_cast<device const uint*>(static_cast<device const char*>(a.p[7]) + off_c);
        const float vsc = float(static_cast<device const half*>(a.p[8])[off_s]);
        k0 = float4(as_type<char4>(kw)) * ksc;
        v0 = float4(as_type<char4>(vw)) * vsc;
    } else {
        const ulong off = row_kv * 128ul + ulong(d0);
        const uint2 kw = *reinterpret_cast<device const uint2*>(static_cast<device const half*>(a.p[1]) + off);
        const uint2 vw = *reinterpret_cast<device const uint2*>(static_cast<device const half*>(a.p[2]) + off);
        k0 = float4(as_type<half4>(kw));
        v0 = float4(as_type<half4>(vw));
    }
}

// Vectorized coalesced GQA-8 attention for dim == 128 (Q8_0: 32-bit uint + scale; FP16: 64-bit uint2).
// Eliminates scalar loads and covers GQA up to 8 in a single KV sweep without TG Q staging.
// Note: avoid break/continue inside unrolled head loops so Apple Metal LLVM keeps all arrays in VGPRs.
template <bool IS_Q8>
kernel void poly_attention_128_g8_t(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + 7) / 8;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * 8;
    const int nh_tile = min(8, per_kv - hp0);
    const int t = int(group.y);
    const ulong head0 = ulong(t) * ulong(a.heads) + ulong(kh * per_kv + hp0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;
    const long own = start + t;
    long lo = a.window > 0 ? max(0L, own - a.window + 1) : 0;
    long hi = a.whole ? start + a.rows - 1 : own;
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + splits) / splits, 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int hp = 0; hp < nh_tile; ++hp) {
                    device float* run = static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                    run[0] = -INFINITY;
                    run[1] = 0.0f;
                }
            }
            return;
        }
    }
    const long per = splits > 1 ? 8 : 128;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    if (used == 1u && sg != 0u) return;

    const uint d0 = lane * 4u;
    const uint sb = lane >> 3u;
    const float sc2 = a.scale * kLog2E;
    float4 q0[8];
    float4 acc0[8];
    float maximum[8], denom[8];
    device const float* q_base = static_cast<device const float*>(a.p[0]) + head0 * 128ul;
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 8; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        q0[hp] = hp < nh_tile
            ? float4(*reinterpret_cast<device const packed_float4*>(q_base + ulong(hp) * 128ul + ulong(d0))) * sc2
            : float4(0.0f);
    }

    if (a.ring == 0) {
        for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
            const ulong row_kv = ulong(p) * ulong(a.kv) + ulong(kh);
            float4 k0, v0;
            poly_attn128_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, v0);

#pragma clang loop unroll(full)
            for (int hp = 0; hp < 8; ++hp) {
                if (hp < nh_tile) {
                    const float s = simd_sum(dot(q0[hp], k0));
                    if (s > maximum[hp]) {
                        const float kp = maximum[hp] == -INFINITY ? 0.0f : fast::exp2(maximum[hp] - s);
                        maximum[hp] = s;
                        denom[hp] = fma(denom[hp], kp, 1.0f);
                        acc0[hp] = fma(acc0[hp], float4(kp), v0);
                    } else {
                        const float wt = fast::exp2(s - maximum[hp]);
                        denom[hp] += wt;
                        acc0[hp] = fma(float4(wt), v0, acc0[hp]);
                    }
                }
            }
        }
    } else {
        for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
            const ulong row_kv = ulong(p % a.ring) * ulong(a.kv) + ulong(kh);
            float4 k0, v0;
            poly_attn128_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, v0);

#pragma clang loop unroll(full)
            for (int hp = 0; hp < 8; ++hp) {
                if (hp < nh_tile) {
                    const float s = simd_sum(dot(q0[hp], k0));
                    if (s > maximum[hp]) {
                        const float kp = maximum[hp] == -INFINITY ? 0.0f : fast::exp2(maximum[hp] - s);
                        maximum[hp] = s;
                        denom[hp] = fma(denom[hp], kp, 1.0f);
                        acc0[hp] = fma(acc0[hp], float4(kp), v0);
                    } else {
                        const float wt = fast::exp2(s - maximum[hp]);
                        denom[hp] += wt;
                        acc0[hp] = fma(float4(wt), v0, acc0[hp]);
                    }
                }
            }
        }
    }

    if (used == 1u) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 8; ++hp) {
            if (hp < nh_tile) {
                if (splits > 1) {
                    device float* run = static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                    if (lane == 0u) { run[0] = denom[hp] > 0.0f ? maximum[hp] * kLn2 : -INFINITY; run[1] = denom[hp]; }
                    *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(acc0[hp]);
                } else {
                    device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 128ul;
                    const float inv_d = denom[hp] > 0.0f ? 1.0f / denom[hp] : 0.0f;
                    *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(acc0[hp] * inv_d);
                    if (a.p[10] && lane == 0u) {
                        device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
                        ml[0] = denom[hp] > 0.0f ? maximum[hp] * kLn2 : -INFINITY;
                        ml[1] = denom[hp];
                    }
                }
            }
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 8; ++hp) {
            if (hp < nh_tile) {
                if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[hp]; l[ulong(hp) * used + sg] = denom[hp]; }
                threadgroup float* vp = v + (ulong(hp) * used + sg) * 128ul;
                *reinterpret_cast<threadgroup float4*>(vp + d0) = acc0[hp];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        float4 s0 = float4(0.0f);
        for (uint g = 0u; g < used; ++g) {
            const float lg = l[ulong(hp) * used + g];
            if (lg > 0.0f) {
                const float wg = exp2(m[ulong(hp) * used + g] - top);
                total += lg * wg;
                threadgroup const float* vp = v + (ulong(hp) * used + g) * 128ul;
                s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0), wg, s0);
            }
        }
        device float* run = splits > 1 ? (static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul) : nullptr;
        device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 128ul;
        if (run && lane == 0u) { run[0] = total > 0.0f ? top * kLn2 : -INFINITY; run[1] = total; }
        else if (!run && a.p[10] && lane == 0u) {
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
            ml[0] = total > 0.0f ? top * kLn2 : -INFINITY;
            ml[1] = total;
        }
        const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
        if (run) {
            *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(s0);
        } else {
            *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(s0 * inv_t);
        }
    }
}
template [[host_name("poly_attention_128_q8_g8")]]  kernel decltype(poly_attention_128_g8_t<true>)  poly_attention_128_g8_t<true>;
template [[host_name("poly_attention_128_f16_g8")]] kernel decltype(poly_attention_128_g8_t<false>) poly_attention_128_g8_t<false>;

// Multi-row Q-sharing vectorized attention for dim == 128 (Q8_0 & FP16; speculative verify rows 2..8).
// Packs up to R_MAX query rows x H_MAX query heads into a single KV sweep, aliasing sq and per-row
// SG reduction buffers in dynamic threadgroup memory `part` to keep TG memory <= 16.25 KiB.
// Note: avoid break/continue inside unrolled loops so Apple Metal LLVM keeps all accumulators in VGPRs.
template <bool IS_Q8, int R_MAX, int H_MAX>
kernel void poly_attention_128_mr_t(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + H_MAX - 1) / H_MAX;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * H_MAX;
    const int nh_tile = min(H_MAX, per_kv - hp0);
    const int r0 = int(group.y) * R_MAX;
    const int r_tile = min(R_MAX, a.rows - r0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;

    const long own0 = start + long(r0);
    const long hi_whole = start + long(a.rows) - 1L;
    long lo = a.window > 0 ? max(0L, own0 - long(a.window) + 1L) : 0L;
    long hi = a.whole ? hi_whole : (own0 + long(r_tile - 1));
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + long(splits)) / long(splits), 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1L);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int ri = 0; ri < r_tile; ++ri) {
                    const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
                    for (int hp = 0; hp < nh_tile; ++hp) {
                        device float* run = static_cast<device float*>(a.p[9]) +
                            ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                        run[0] = -INFINITY;
                        run[1] = 0.0f;
                    }
                }
            }
            return;
        }
    }

    const long per = splits > 1 ? 8L : 128L;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    const uint d0 = lane * 4u;
    const uint sb = lane >> 3u;
    const float sc2 = a.scale * kLog2E;

    threadgroup float* sq = part;
    const int total_slots = r_tile * nh_tile;
    for (int s_idx = int(sg); s_idx < total_slots; s_idx += int(groups)) {
        const int ri = s_idx / nh_tile;
        const int hp = s_idx - ri * nh_tile;
        const ulong h_idx = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0 + hp);
        const float4 qv = float4(*reinterpret_cast<device const packed_float4*>(
            static_cast<device const float*>(a.p[0]) + h_idx * 128ul + ulong(d0))) * sc2;
        *reinterpret_cast<threadgroup float4*>(sq + ulong(s_idx) * 128ul + ulong(d0)) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (used == 1u && sg != 0u) return;

    float4 acc0[R_MAX * H_MAX];
    float maximum[R_MAX * H_MAX], denom[R_MAX * H_MAX];
#pragma clang loop unroll(full)
    for (int i = 0; i < R_MAX * H_MAX; ++i) {
        acc0[i] = float4(0.0f);
        maximum[i] = -INFINITY;
        denom[i] = 0.0f;
    }

    const long lo_last = a.window > 0 ? max(0L, own0 + long(r_tile - 1) - long(a.window) + 1L) : 0L;
    const long hi_first = a.whole ? hi_whole : own0;
    const bool all_active = (lo >= lo_last && hi <= hi_first);

    if (all_active && a.ring == 0) {
        for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
            const ulong row_kv = ulong(p) * ulong(a.kv) + ulong(kh);
            float4 k0, v0;
            poly_attn128_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, v0);

#pragma clang loop unroll(full)
            for (int ri = 0; ri < R_MAX; ++ri) {
                if (ri < r_tile) {
                    threadgroup const float* sq_row = sq + ulong(ri * nh_tile) * 128ul;
#pragma clang loop unroll(full)
                    for (int hp = 0; hp < H_MAX; ++hp) {
                        if (hp < nh_tile) {
                            const int slot = ri * H_MAX + hp;
                            const float4 qv = *reinterpret_cast<threadgroup const float4*>(sq_row + ulong(hp) * 128ul + ulong(d0));
                            const float s = simd_sum(dot(qv, k0));
                            if (s > maximum[slot]) {
                                const float kp = maximum[slot] == -INFINITY ? 0.0f : fast::exp2(maximum[slot] - s);
                                maximum[slot] = s;
                                denom[slot] = fma(denom[slot], kp, 1.0f);
                                acc0[slot] = fma(acc0[slot], float4(kp), v0);
                            } else {
                                const float wt = fast::exp2(s - maximum[slot]);
                                denom[slot] += wt;
                                acc0[slot] = fma(float4(wt), v0, acc0[slot]);
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
            const ulong row_kv = ulong(a.ring ? p % a.ring : p) * ulong(a.kv) + ulong(kh);
            float4 k0, v0;
            poly_attn128_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, v0);

#pragma clang loop unroll(full)
            for (int ri = 0; ri < R_MAX; ++ri) {
                const long own_r = own0 + long(ri);
                const long lo_i = a.window > 0 ? max(0L, own_r - long(a.window) + 1L) : 0L;
                const long hi_i = a.whole ? hi_whole : own_r;
                if (ri < r_tile && p >= lo_i && p <= hi_i) {
                    threadgroup const float* sq_row = sq + ulong(ri * nh_tile) * 128ul;
#pragma clang loop unroll(full)
                    for (int hp = 0; hp < H_MAX; ++hp) {
                        if (hp < nh_tile) {
                            const int slot = ri * H_MAX + hp;
                            const float4 qv = *reinterpret_cast<threadgroup const float4*>(sq_row + ulong(hp) * 128ul + ulong(d0));
                            const float s = simd_sum(dot(qv, k0));
                            if (s > maximum[slot]) {
                                const float kp = maximum[slot] == -INFINITY ? 0.0f : fast::exp2(maximum[slot] - s);
                                maximum[slot] = s;
                                denom[slot] = fma(denom[slot], kp, 1.0f);
                                acc0[slot] = fma(acc0[slot], float4(kp), v0);
                            } else {
                                const float wt = fast::exp2(s - maximum[slot]);
                                denom[slot] += wt;
                                acc0[slot] = fma(float4(wt), v0, acc0[slot]);
                            }
                        }
                    }
                }
            }
        }
    }

    if (used == 1u) {
#pragma clang loop unroll(full)
        for (int ri = 0; ri < R_MAX; ++ri) {
            if (ri < r_tile) {
                const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
#pragma clang loop unroll(full)
                for (int hp = 0; hp < H_MAX; ++hp) {
                    if (hp < nh_tile) {
                        const int slot = ri * H_MAX + hp;
                        if (splits > 1) {
                            device float* run = static_cast<device float*>(a.p[9]) +
                                ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                            if (lane == 0u) { run[0] = denom[slot] > 0.0f ? maximum[slot] * kLn2 : -INFINITY; run[1] = denom[slot]; }
                            *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(acc0[slot]);
                        } else {
                            device float* out = static_cast<device float*>(a.p[3]) + (row_head0 + ulong(hp)) * 128ul;
                            const float inv_d = denom[slot] > 0.0f ? 1.0f / denom[slot] : 0.0f;
                            *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(acc0[slot] * inv_d);
                            if (a.p[10] && lane == 0u) {
                                device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (row_head0 + ulong(hp));
                                ml[0] = denom[slot] > 0.0f ? maximum[slot] * kLn2 : -INFINITY;
                                ml[1] = denom[slot];
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
#pragma clang loop unroll(full)
    for (int ri = 0; ri < R_MAX; ++ri) {
        if (ri < r_tile) {
            if (ri > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < used) {
#pragma clang loop unroll(full)
                for (int hp = 0; hp < H_MAX; ++hp) {
                    if (hp < nh_tile) {
                        const int slot = ri * H_MAX + hp;
                        if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[slot]; l[ulong(hp) * used + sg] = denom[slot]; }
                        threadgroup float* vp = v + (ulong(hp) * used + sg) * 128ul;
                        *reinterpret_cast<threadgroup float4*>(vp + d0) = acc0[slot];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
            for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
                float top = -INFINITY, total = 0.0f;
                for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
                float4 s0 = float4(0.0f);
                for (uint g = 0u; g < used; ++g) {
                    const float lg = l[ulong(hp) * used + g];
                    if (lg > 0.0f) {
                        const float wg = exp2(m[ulong(hp) * used + g] - top);
                        total += lg * wg;
                        threadgroup const float* vp = v + (ulong(hp) * used + g) * 128ul;
                        s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0), wg, s0);
                    }
                }
                device float* run = splits > 1
                    ? (static_cast<device float*>(a.p[9]) + ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul)
                    : nullptr;
                device float* out = static_cast<device float*>(a.p[3]) + (row_head0 + ulong(hp)) * 128ul;
                if (run && lane == 0u) { run[0] = total > 0.0f ? top * kLn2 : -INFINITY; run[1] = total; }
                else if (!run && a.p[10] && lane == 0u) {
                    device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (row_head0 + ulong(hp));
                    ml[0] = total > 0.0f ? top * kLn2 : -INFINITY;
                    ml[1] = total;
                }
                const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
                if (run) {
                    *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(s0);
                } else {
                    *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(s0 * inv_t);
                }
            }
        }
    }
}
template [[host_name("poly_attention_128_q8_r2g6")]]  kernel decltype(poly_attention_128_mr_t<true, 2, 6>)  poly_attention_128_mr_t<true, 2, 6>;
template [[host_name("poly_attention_128_q8_r4g4")]]  kernel decltype(poly_attention_128_mr_t<true, 4, 4>)  poly_attention_128_mr_t<true, 4, 4>;
template [[host_name("poly_attention_128_f16_r2g6")]] kernel decltype(poly_attention_128_mr_t<false, 2, 6>) poly_attention_128_mr_t<false, 2, 6>;
template [[host_name("poly_attention_128_f16_r4g4")]] kernel decltype(poly_attention_128_mr_t<false, 4, 4>) poly_attention_128_mr_t<false, 4, 4>;

// Coalesced KV load + dequant for dim == 256 (Q8_0: 64-bit uint2 + single half scale; FP16: 128-bit uint4).
// Reads base pointers directly from constant Args& so they stay in uniform/constant registers (zero VGPR cost).
template <bool IS_Q8>
inline void poly_attn256_load_kv(ulong row_kv, uint d0, uint sb, constant Args& a,
                                 thread float4& k0, thread float4& k1,
                                 thread float4& v0, thread float4& v1) {
    if (IS_Q8) {
        const ulong off_c = row_kv * 256ul + ulong(d0);
        const ulong off_s = row_kv * 8ul + ulong(sb);
        const uint2 kw = *reinterpret_cast<device const uint2*>(static_cast<device const char*>(a.p[5]) + off_c);
        const float ksc = float(static_cast<device const half*>(a.p[6])[off_s]);
        const uint2 vw = *reinterpret_cast<device const uint2*>(static_cast<device const char*>(a.p[7]) + off_c);
        const float vsc = float(static_cast<device const half*>(a.p[8])[off_s]);
        k0 = float4(as_type<char4>(kw.x)) * ksc;
        k1 = float4(as_type<char4>(kw.y)) * ksc;
        v0 = float4(as_type<char4>(vw.x)) * vsc;
        v1 = float4(as_type<char4>(vw.y)) * vsc;
    } else {
        const ulong off = row_kv * 256ul + ulong(d0);
        const uint4 kw = *reinterpret_cast<device const uint4*>(static_cast<device const half*>(a.p[1]) + off);
        const uint4 vw = *reinterpret_cast<device const uint4*>(static_cast<device const half*>(a.p[2]) + off);
        k0 = float4(as_type<half4>(kw.xy));
        k1 = float4(as_type<half4>(kw.zw));
        v0 = float4(as_type<half4>(vw.xy));
        v1 = float4(as_type<half4>(vw.zw));
    }
}

// Vectorized dim == 256 single-row decode attention for Q8_0 and FP16 KV caches.
// Loads pre-scaled Q directly into VGPRs (eliminating 4 KiB static TGSM staging and barrier),
// uses single fast::exp2() per head, and specializes HAS_RING at compile time so there is only
// one KV loop per kernel (preventing Apple Metal LLVM VGPR array spills) with zero modulo in the ring loop.
template <bool IS_Q8, int G, bool FULL, bool HAS_RING>
kernel void poly_attention_256_fast(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + G - 1) / G;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * G;
    const int nh_tile = FULL ? G : min(G, per_kv - hp0);
    const int t = int(group.y);
    const ulong head0 = ulong(t) * ulong(a.heads) + ulong(kh * per_kv + hp0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;
    const long own = start + long(t);
    long lo = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
    long hi = a.whole ? (start + long(a.rows) - 1L) : own;
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + long(splits)) / long(splits), 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1L);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int hp = 0; hp < nh_tile; ++hp) {
                    device float* run = static_cast<device float*>(a.p[9]) +
                        ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                    run[0] = -INFINITY;
                    run[1] = 0.0f;
                }
            }
            return;
        }
    }
    const long per = splits > 1 ? 8L : 128L;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    if (used == 1u && sg != 0u) return;

    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;
    const float sc2 = a.scale * kLog2E;
    float4 q0[G], q1[G];
    float4 acc0[G], acc1[G];
    float maximum[G], denom[G];
    device const float* q_base = static_cast<device const float*>(a.p[0]) + head0 * 256ul + ulong(d0);
#pragma clang loop unroll(full)
    for (int hp = 0; hp < G; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        acc1[hp] = float4(0.0f);
        if (FULL || hp < nh_tile) {
            device const float* qp = q_base + ulong(hp) * 256ul;
            q0[hp] = float4(*reinterpret_cast<device const packed_float4*>(qp))      * sc2;
            q1[hp] = float4(*reinterpret_cast<device const packed_float4*>(qp + 4u)) * sc2;
        } else {
            q0[hp] = float4(0.0f);
            q1[hp] = float4(0.0f);
        }
    }

    const long p0 = lo + long(sg);
    const uint n_iter = (sg < used && p0 <= hi) ? uint((hi - p0) / long(used) + 1L) : 0u;
    const uint ring_u = HAS_RING ? uint(a.ring) : 1u;
    const uint step_mod = HAS_RING ? (used < ring_u ? used : (used % ring_u)) : 0u;
    uint rslot = (HAS_RING && n_iter > 0u) ? uint(ulong(p0) % ulong(ring_u)) : 0u;
    ulong row_lin = (!HAS_RING && n_iter > 0u) ? (ulong(p0) * ulong(a.kv) + ulong(kh)) : 0ul;
    const ulong row_step = ulong(used) * ulong(a.kv);
    for (uint it = 0u; it < n_iter; ++it) {
        const ulong row_kv = HAS_RING ? (ulong(rslot) * ulong(a.kv) + ulong(kh)) : row_lin;
        float4 k0, k1, v0, v1;
        poly_attn256_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, k1, v0, v1);
#pragma clang loop unroll(full)
        for (int hp = 0; hp < G; ++hp) {
            if (FULL || hp < nh_tile) {
                const float s = simd_sum(dot(q0[hp], k0) + dot(q1[hp], k1));
                if (s > maximum[hp]) {
                    const float kp = maximum[hp] == -INFINITY ? 0.0f : fast::exp2(maximum[hp] - s);
                    maximum[hp] = s;
                    denom[hp] = fma(denom[hp], kp, 1.0f);
                    acc0[hp] = fma(acc0[hp], float4(kp), v0);
                    acc1[hp] = fma(acc1[hp], float4(kp), v1);
                } else {
                    const float wt = fast::exp2(s - maximum[hp]);
                    denom[hp] += wt;
                    acc0[hp] = fma(float4(wt), v0, acc0[hp]);
                    acc1[hp] = fma(float4(wt), v1, acc1[hp]);
                }
            }
        }
        if (HAS_RING) {
            const uint next_slot = rslot + step_mod;
            rslot = next_slot >= ring_u ? next_slot - ring_u : next_slot;
        } else {
            row_lin += row_step;
        }
    }

    if (used == 1u) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < G; ++hp) {
            if (FULL || hp < nh_tile) {
                if (splits > 1) {
                    device float* run = static_cast<device float*>(a.p[9]) +
                        ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                    if (lane == 0u) { run[0] = denom[hp] > 0.0f ? maximum[hp] * kLn2 : -INFINITY; run[1] = denom[hp]; }
                    *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(acc0[hp]);
                    *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(acc1[hp]);
                } else {
                    device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 256ul;
                    const float inv_d = denom[hp] > 0.0f ? 1.0f / denom[hp] : 0.0f;
                    *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(acc0[hp] * inv_d);
                    *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(acc1[hp] * inv_d);
                    if (a.p[10] && lane == 0u) {
                        device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
                        ml[0] = denom[hp] > 0.0f ? maximum[hp] * kLn2 : -INFINITY;
                        ml[1] = denom[hp];
                    }
                }
            }
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < G; ++hp) {
            if (FULL || hp < nh_tile) {
                if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[hp]; l[ulong(hp) * used + sg] = denom[hp]; }
                threadgroup float* vp = v + (ulong(hp) * used + sg) * 256ul;
                *reinterpret_cast<threadgroup float4*>(vp + d0)      = acc0[hp];
                *reinterpret_cast<threadgroup float4*>(vp + d0 + 4u) = acc1[hp];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (uint g = 0u; g < used; ++g) {
            const float lg = l[ulong(hp) * used + g];
            if (lg > 0.0f) {
                const float wg = exp2(m[ulong(hp) * used + g] - top);
                total += lg * wg;
                threadgroup const float* vp = v + (ulong(hp) * used + g) * 256ul;
                s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0),      wg, s0);
                s1 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0 + 4u), wg, s1);
            }
        }
        device float* run = splits > 1
            ? (static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul)
            : nullptr;
        device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 256ul;
        if (run && lane == 0u) { run[0] = total > 0.0f ? top * kLn2 : -INFINITY; run[1] = total; }
        else if (!run && a.p[10] && lane == 0u) {
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
            ml[0] = total > 0.0f ? top * kLn2 : -INFINITY;
            ml[1] = total;
        }
        const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
        if (run) {
            *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(s0);
            *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(s1);
        } else {
            *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(s0 * inv_t);
            *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(s1 * inv_t);
        }
    }
}

template [[host_name("poly_attention_256_q8_g1")]]        kernel decltype(poly_attention_256_fast<true, 1, true, false>)  poly_attention_256_fast<true, 1, true, false>;
template [[host_name("poly_attention_256_q8_g2")]]        kernel decltype(poly_attention_256_fast<true, 2, true, false>)  poly_attention_256_fast<true, 2, true, false>;
template [[host_name("poly_attention_256_q8_g4")]]        kernel decltype(poly_attention_256_fast<true, 4, true, false>)  poly_attention_256_fast<true, 4, true, false>;
template [[host_name("poly_attention_256_q8_g4p")]]       kernel decltype(poly_attention_256_fast<true, 4, false, false>) poly_attention_256_fast<true, 4, false, false>;
template [[host_name("poly_attention_256_q8_g1_ring")]]   kernel decltype(poly_attention_256_fast<true, 1, true, true>)   poly_attention_256_fast<true, 1, true, true>;
template [[host_name("poly_attention_256_q8_g2_ring")]]   kernel decltype(poly_attention_256_fast<true, 2, true, true>)   poly_attention_256_fast<true, 2, true, true>;
template [[host_name("poly_attention_256_q8_g4_ring")]]   kernel decltype(poly_attention_256_fast<true, 4, true, true>)   poly_attention_256_fast<true, 4, true, true>;
template [[host_name("poly_attention_256_q8_g4p_ring")]]  kernel decltype(poly_attention_256_fast<true, 4, false, true>)  poly_attention_256_fast<true, 4, false, true>;
template [[host_name("poly_attention_256_f16_g1")]]       kernel decltype(poly_attention_256_fast<false, 1, true, false>) poly_attention_256_fast<false, 1, true, false>;
template [[host_name("poly_attention_256_f16_g2")]]       kernel decltype(poly_attention_256_fast<false, 2, true, false>) poly_attention_256_fast<false, 2, true, false>;
template [[host_name("poly_attention_256_f16_g4")]]       kernel decltype(poly_attention_256_fast<false, 4, true, false>) poly_attention_256_fast<false, 4, true, false>;
template [[host_name("poly_attention_256_f16_g4p")]]      kernel decltype(poly_attention_256_fast<false, 4, false, false>) poly_attention_256_fast<false, 4, false, false>;
template [[host_name("poly_attention_256_f16_g1_ring")]]  kernel decltype(poly_attention_256_fast<false, 1, true, true>)  poly_attention_256_fast<false, 1, true, true>;
template [[host_name("poly_attention_256_f16_g2_ring")]]  kernel decltype(poly_attention_256_fast<false, 2, true, true>)  poly_attention_256_fast<false, 2, true, true>;
template [[host_name("poly_attention_256_f16_g4_ring")]]  kernel decltype(poly_attention_256_fast<false, 4, true, true>)  poly_attention_256_fast<false, 4, true, true>;
template [[host_name("poly_attention_256_f16_g4p_ring")]] kernel decltype(poly_attention_256_fast<false, 4, false, true>) poly_attention_256_fast<false, 4, false, true>;

// Multi-row Q-sharing vectorized attention for dim == 256 (rows 2..8: MTP/lookup verify and batched decode).
// Packs 2 query rows x H_MAX query heads into ONE single unmasked core KV loop over [core_lo, core_hi],
// peeling at most 1 window-prefix key (row 0) and 1 causal-suffix key (row 1) on sg==0 after the loop.
// Having a single KV loop + compile-time HAS_RING keeps all 8 accumulators in VGPRs with zero stack spills.
template <bool IS_Q8, int H_MAX, bool FULL, bool HAS_RING>
kernel void poly_attention_256_mr(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                  uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    constexpr int R_MAX = 2;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + H_MAX - 1) / H_MAX;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * H_MAX;
    const int nh_tile = FULL ? H_MAX : min(H_MAX, per_kv - hp0);
    const int r0 = int(group.y) * R_MAX;
    const int r_tile = FULL ? R_MAX : min(R_MAX, a.rows - r0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;

    const long own0 = start + long(r0);
    const long hi_whole = start + long(a.rows) - 1L;
    const long lo0 = a.window > 0 ? max(0L, own0 - long(a.window) + 1L) : 0L;
    const long hi0 = a.whole ? hi_whole : own0;
    const bool has_r1 = FULL || (r_tile > 1);
    const long lo1 = has_r1 ? (a.window > 0 ? max(0L, own0 + 1L - long(a.window) + 1L) : 0L) : lo0;
    const long hi1 = has_r1 ? (a.whole ? hi_whole : (own0 + 1L)) : hi0;
    long lo = lo0;
    long hi = hi1;
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + long(splits)) / long(splits), 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1L);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int ri = 0; ri < r_tile; ++ri) {
                    const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
                    for (int hp = 0; hp < nh_tile; ++hp) {
                        device float* run = static_cast<device float*>(a.p[9]) +
                            ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                        run[0] = -INFINITY;
                        run[1] = 0.0f;
                    }
                }
            }
            return;
        }
    }

    const long per = splits > 1 ? 8L : 128L;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;
    const float sc2 = a.scale * kLog2E;

    threadgroup float4* sq4 = reinterpret_cast<threadgroup float4*>(part);
    const int total_slots = r_tile * nh_tile;
    for (int s_idx = int(sg); s_idx < total_slots; s_idx += int(groups)) {
        const int ri = s_idx / nh_tile;
        const int hp = s_idx - ri * nh_tile;
        const ulong h_idx = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0 + hp);
        device const float* qp = static_cast<device const float*>(a.p[0]) + h_idx * 256ul + ulong(d0);
        const float4 q0 = float4(*reinterpret_cast<device const packed_float4*>(qp))      * sc2;
        const float4 q1 = float4(*reinterpret_cast<device const packed_float4*>(qp + 4u)) * sc2;
        sq4[ulong(s_idx) * 64ul + ulong(lane)]        = q0;
        sq4[ulong(s_idx) * 64ul + 32ul + ulong(lane)] = q1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (used == 1u && sg != 0u) return;

    float4 acc0[R_MAX * H_MAX], acc1[R_MAX * H_MAX];
    float maximum[R_MAX * H_MAX], denom[R_MAX * H_MAX];
#pragma clang loop unroll(full)
    for (int i = 0; i < R_MAX * H_MAX; ++i) {
        acc0[i] = float4(0.0f);
        acc1[i] = float4(0.0f);
        maximum[i] = -INFINITY;
        denom[i] = 0.0f;
    }

    // Core interval [core_lo, core_hi] where all r_tile rows are active; at most 1 prefix key (lo < lo1, row 0)
    // and 1 suffix key (hi > hi0, row 1) fall outside and are peeled onto sg == 0 after the main loop.
    const long core_lo = has_r1 ? max(lo, lo1) : lo;
    const long core_hi = min(hi, hi0);
    const long p0 = core_lo + long(sg);
    const uint n_iter = (sg < used && p0 <= core_hi) ? uint((core_hi - p0) / long(used) + 1L) : 0u;
    const uint ring_u = HAS_RING ? uint(a.ring) : 1u;
    const uint step_mod = HAS_RING ? (used < ring_u ? used : (used % ring_u)) : 0u;
    uint rslot = (HAS_RING && n_iter > 0u) ? uint(ulong(p0) % ulong(ring_u)) : 0u;
    ulong row_lin = (!HAS_RING && n_iter > 0u) ? (ulong(p0) * ulong(a.kv) + ulong(kh)) : 0ul;
    const ulong row_step = ulong(used) * ulong(a.kv);
    for (uint it = 0u; it < n_iter; ++it) {
        const ulong row_kv = HAS_RING ? (ulong(rslot) * ulong(a.kv) + ulong(kh)) : row_lin;
        float4 k0, k1, v0, v1;
        poly_attn256_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, k1, v0, v1);
        if (FULL) {
#pragma clang loop unroll(full)
            for (int slot = 0; slot < R_MAX * H_MAX; ++slot) {
                const float4 q0 = sq4[ulong(slot) * 64ul + ulong(lane)];
                const float4 q1 = sq4[ulong(slot) * 64ul + 32ul + ulong(lane)];
                const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                if (s > maximum[slot]) {
                    const float kp = maximum[slot] == -INFINITY ? 0.0f : fast::exp2(maximum[slot] - s);
                    maximum[slot] = s;
                    denom[slot] = fma(denom[slot], kp, 1.0f);
                    acc0[slot] = fma(acc0[slot], float4(kp), v0);
                    acc1[slot] = fma(acc1[slot], float4(kp), v1);
                } else {
                    const float wt = fast::exp2(s - maximum[slot]);
                    denom[slot] += wt;
                    acc0[slot] = fma(float4(wt), v0, acc0[slot]);
                    acc1[slot] = fma(float4(wt), v1, acc1[slot]);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int ri = 0; ri < R_MAX; ++ri) {
                if (ri < r_tile) {
                    threadgroup const float4* sq_row = sq4 + ulong(ri * nh_tile) * 64ul;
#pragma clang loop unroll(full)
                    for (int hp = 0; hp < H_MAX; ++hp) {
                        if (hp < nh_tile) {
                            const int slot = ri * H_MAX + hp;
                            const float4 q0 = sq_row[ulong(hp) * 64ul + ulong(lane)];
                            const float4 q1 = sq_row[ulong(hp) * 64ul + 32ul + ulong(lane)];
                            const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                            if (s > maximum[slot]) {
                                const float kp = maximum[slot] == -INFINITY ? 0.0f : fast::exp2(maximum[slot] - s);
                                maximum[slot] = s;
                                denom[slot] = fma(denom[slot], kp, 1.0f);
                                acc0[slot] = fma(acc0[slot], float4(kp), v0);
                                acc1[slot] = fma(acc1[slot], float4(kp), v1);
                            } else {
                                const float wt = fast::exp2(s - maximum[slot]);
                                denom[slot] += wt;
                                acc0[slot] = fma(float4(wt), v0, acc0[slot]);
                                acc1[slot] = fma(float4(wt), v1, acc1[slot]);
                            }
                        }
                    }
                }
            }
        }
        if (HAS_RING) {
            const uint next_slot = rslot + step_mod;
            rslot = next_slot >= ring_u ? next_slot - ring_u : next_slot;
        } else {
            row_lin += row_step;
        }
    }

    // Peel at most 1 window-prefix key (p = lo, row 0 only) on sg == 0.
    if (sg == 0u && has_r1 && lo < lo1 && lo <= hi && lo <= hi0) {
        const ulong row_kv = (HAS_RING ? ulong(ulong(lo) % ulong(ring_u)) : ulong(lo)) * ulong(a.kv) + ulong(kh);
        float4 k0, k1, v0, v1;
        poly_attn256_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, k1, v0, v1);
#pragma clang loop unroll(full)
        for (int hp = 0; hp < H_MAX; ++hp) {
            if (FULL || hp < nh_tile) {
                const float4 q0 = sq4[ulong(hp) * 64ul + ulong(lane)];
                const float4 q1 = sq4[ulong(hp) * 64ul + 32ul + ulong(lane)];
                const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                if (s > maximum[hp]) {
                    const float kp = maximum[hp] == -INFINITY ? 0.0f : fast::exp2(maximum[hp] - s);
                    maximum[hp] = s;
                    denom[hp] = fma(denom[hp], kp, 1.0f);
                    acc0[hp] = fma(acc0[hp], float4(kp), v0);
                    acc1[hp] = fma(acc1[hp], float4(kp), v1);
                } else {
                    const float wt = fast::exp2(s - maximum[hp]);
                    denom[hp] += wt;
                    acc0[hp] = fma(float4(wt), v0, acc0[hp]);
                    acc1[hp] = fma(float4(wt), v1, acc1[hp]);
                }
            }
        }
    }

    // Peel at most 1 causal-suffix key (p = hi, row 1 only) on sg == 0.
    if (sg == 0u && has_r1 && hi > hi0 && hi >= lo && hi >= lo1) {
        const ulong row_kv = (HAS_RING ? ulong(ulong(hi) % ulong(ring_u)) : ulong(hi)) * ulong(a.kv) + ulong(kh);
        float4 k0, k1, v0, v1;
        poly_attn256_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, k1, v0, v1);
        threadgroup const float4* sq_row1 = sq4 + ulong(nh_tile) * 64ul;
#pragma clang loop unroll(full)
        for (int hp = 0; hp < H_MAX; ++hp) {
            if (FULL || hp < nh_tile) {
                const int slot = H_MAX + hp;
                const float4 q0 = sq_row1[ulong(hp) * 64ul + ulong(lane)];
                const float4 q1 = sq_row1[ulong(hp) * 64ul + 32ul + ulong(lane)];
                const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                if (s > maximum[slot]) {
                    const float kp = maximum[slot] == -INFINITY ? 0.0f : fast::exp2(maximum[slot] - s);
                    maximum[slot] = s;
                    denom[slot] = fma(denom[slot], kp, 1.0f);
                    acc0[slot] = fma(acc0[slot], float4(kp), v0);
                    acc1[slot] = fma(acc1[slot], float4(kp), v1);
                } else {
                    const float wt = fast::exp2(s - maximum[slot]);
                    denom[slot] += wt;
                    acc0[slot] = fma(float4(wt), v0, acc0[slot]);
                    acc1[slot] = fma(float4(wt), v1, acc1[slot]);
                }
            }
        }
    }

    if (used == 1u) {
        for (int ri = 0; ri < r_tile; ++ri) {
            const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
#pragma clang loop unroll(full)
            for (int hp = 0; hp < H_MAX; ++hp) {
                if (FULL || hp < nh_tile) {
                    const int slot = ri * H_MAX + hp;
                    if (splits > 1) {
                        device float* run = static_cast<device float*>(a.p[9]) +
                            ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                        if (lane == 0u) { run[0] = denom[slot] > 0.0f ? maximum[slot] * kLn2 : -INFINITY; run[1] = denom[slot]; }
                        *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(acc0[slot]);
                        *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(acc1[slot]);
                    } else {
                        device float* out = static_cast<device float*>(a.p[3]) + (row_head0 + ulong(hp)) * 256ul;
                        const float inv_d = denom[slot] > 0.0f ? 1.0f / denom[slot] : 0.0f;
                        *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(acc0[slot] * inv_d);
                        *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(acc1[slot] * inv_d);
                        if (a.p[10] && lane == 0u) {
                            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (row_head0 + ulong(hp));
                            ml[0] = denom[slot] > 0.0f ? maximum[slot] * kLn2 : -INFINITY;
                            ml[1] = denom[slot];
                        }
                    }
                }
            }
        }
        return;
    }

    // Do NOT force-unroll the outer row merge loop across threadgroup_barrier: unrolling both rows into one
    // basic block doubles live VGPR pressure across the barrier and forces Metal LLVM to spill acc0/acc1.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    for (int ri = 0; ri < r_tile; ++ri) {
        if (ri > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < used) {
#pragma clang loop unroll(full)
            for (int hp = 0; hp < H_MAX; ++hp) {
                if (FULL || hp < nh_tile) {
                    const int slot = ri * H_MAX + hp;
                    if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[slot]; l[ulong(hp) * used + sg] = denom[slot]; }
                    threadgroup float* vp = v + (ulong(hp) * used + sg) * 256ul;
                    *reinterpret_cast<threadgroup float4*>(vp + d0)      = acc0[slot];
                    *reinterpret_cast<threadgroup float4*>(vp + d0 + 4u) = acc1[slot];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
        for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
            float top = -INFINITY, total = 0.0f;
            for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
            float4 s0 = float4(0.0f), s1 = float4(0.0f);
            for (uint g = 0u; g < used; ++g) {
                const float lg = l[ulong(hp) * used + g];
                if (lg > 0.0f) {
                    const float wg = exp2(m[ulong(hp) * used + g] - top);
                    total += lg * wg;
                    threadgroup const float* vp = v + (ulong(hp) * used + g) * 256ul;
                    s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0),      wg, s0);
                    s1 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0 + 4u), wg, s1);
                }
            }
            device float* run = splits > 1
                ? (static_cast<device float*>(a.p[9]) + ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul)
                : nullptr;
            device float* out = static_cast<device float*>(a.p[3]) + (row_head0 + ulong(hp)) * 256ul;
            if (run && lane == 0u) { run[0] = total > 0.0f ? top * kLn2 : -INFINITY; run[1] = total; }
            else if (!run && a.p[10] && lane == 0u) {
                device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (row_head0 + ulong(hp));
                ml[0] = total > 0.0f ? top * kLn2 : -INFINITY;
                ml[1] = total;
            }
            const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
            if (run) {
                *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(s0);
                *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(s1);
            } else {
                *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(s0 * inv_t);
                *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(s1 * inv_t);
            }
        }
    }
}

template [[host_name("poly_attention_256_q8_r2g1")]]        kernel decltype(poly_attention_256_mr<true, 1, false, false>)  poly_attention_256_mr<true, 1, false, false>;
template [[host_name("poly_attention_256_q8_r2g2")]]        kernel decltype(poly_attention_256_mr<true, 2, false, false>)  poly_attention_256_mr<true, 2, false, false>;
template [[host_name("poly_attention_256_q8_r2g4")]]        kernel decltype(poly_attention_256_mr<true, 4, true, false>)   poly_attention_256_mr<true, 4, true, false>;
template [[host_name("poly_attention_256_q8_r2g4p")]]       kernel decltype(poly_attention_256_mr<true, 4, false, false>)  poly_attention_256_mr<true, 4, false, false>;
template [[host_name("poly_attention_256_q8_r2g1_ring")]]   kernel decltype(poly_attention_256_mr<true, 1, false, true>)   poly_attention_256_mr<true, 1, false, true>;
template [[host_name("poly_attention_256_q8_r2g2_ring")]]   kernel decltype(poly_attention_256_mr<true, 2, false, true>)   poly_attention_256_mr<true, 2, false, true>;
template [[host_name("poly_attention_256_q8_r2g4_ring")]]   kernel decltype(poly_attention_256_mr<true, 4, true, true>)    poly_attention_256_mr<true, 4, true, true>;
template [[host_name("poly_attention_256_q8_r2g4p_ring")]]  kernel decltype(poly_attention_256_mr<true, 4, false, true>)   poly_attention_256_mr<true, 4, false, true>;
template [[host_name("poly_attention_256_f16_r2g1")]]       kernel decltype(poly_attention_256_mr<false, 1, false, false>) poly_attention_256_mr<false, 1, false, false>;
template [[host_name("poly_attention_256_f16_r2g2")]]       kernel decltype(poly_attention_256_mr<false, 2, false, false>) poly_attention_256_mr<false, 2, false, false>;
template [[host_name("poly_attention_256_f16_r2g4")]]       kernel decltype(poly_attention_256_mr<false, 4, true, false>)  poly_attention_256_mr<false, 4, true, false>;
template [[host_name("poly_attention_256_f16_r2g4p")]]      kernel decltype(poly_attention_256_mr<false, 4, false, false>) poly_attention_256_mr<false, 4, false, false>;
template [[host_name("poly_attention_256_f16_r2g1_ring")]]  kernel decltype(poly_attention_256_mr<false, 1, false, true>)  poly_attention_256_mr<false, 1, false, true>;
template [[host_name("poly_attention_256_f16_r2g2_ring")]]  kernel decltype(poly_attention_256_mr<false, 2, false, true>)  poly_attention_256_mr<false, 2, false, true>;
template [[host_name("poly_attention_256_f16_r2g4_ring")]]  kernel decltype(poly_attention_256_mr<false, 4, true, true>)   poly_attention_256_mr<false, 4, true, true>;
template [[host_name("poly_attention_256_f16_r2g4p_ring")]] kernel decltype(poly_attention_256_mr<false, 4, false, true>)  poly_attention_256_mr<false, 4, false, true>;

// ---- dim == 128, GQA <= 3 attention kernels (STRATA_METAL_ATTN128_G3) ----
// Uses a.pfx_len as sink_len (>= 0, ignored when a.ring > 0) while preserving exact 152-byte Args layout.

inline long poly_attn128_logical_pos(long idx, long n_sink, long lo_0) {
    return (n_sink > 0L && idx < n_sink) ? idx : (lo_0 + (idx - n_sink));
}

inline ulong poly_attn128_ring_row(long p, int ring) {
    return (ring > 0) ? (ulong(p) % ulong(ring)) : ulong(p);
}

inline float poly_attn128_safe_exp2_diff(float x, float m) {
    const float d = x - m;
    return isfinite(d) ? fast::exp2(d) : 0.0f;
}

template <bool IS_Q8>
inline float4 poly_attn128_load_k_f4(ulong row_kv, uint d0, uint sb, constant Args& a) {
    if (IS_Q8) {
        const ulong off_c = row_kv * 128ul + ulong(d0);
        const ulong off_s = row_kv * 4ul + ulong(sb);
        const uint kw = *reinterpret_cast<device const uint*>(static_cast<device const char*>(a.p[5]) + off_c);
        const float ksc = float(static_cast<device const half*>(a.p[6])[off_s]);
        return float4(as_type<char4>(kw)) * ksc;
    } else {
        const ulong off = row_kv * 128ul + ulong(d0);
        const uint2 kw = *reinterpret_cast<device const uint2*>(static_cast<device const half*>(a.p[1]) + off);
        return float4(as_type<half4>(kw));
    }
}

template <bool IS_Q8>
inline float4 poly_attn128_load_v_f4(ulong row_kv, uint d0, uint sb, constant Args& a) {
    if (IS_Q8) {
        const ulong off_c = row_kv * 128ul + ulong(d0);
        const ulong off_s = row_kv * 4ul + ulong(sb);
        const uint vw = *reinterpret_cast<device const uint*>(static_cast<device const char*>(a.p[7]) + off_c);
        const float vsc = float(static_cast<device const half*>(a.p[8])[off_s]);
        return float4(as_type<char4>(vw)) * vsc;
    } else {
        const ulong off = row_kv * 128ul + ulong(d0);
        const uint2 vw = *reinterpret_cast<device const uint2*>(static_cast<device const half*>(a.p[2]) + off);
        return float4(as_type<half4>(vw));
    }
}

template <bool IS_Q8, bool IS_V>
inline half4 poly_attn128_load_kv_h4(ulong row_kv, uint d0, uint sb, constant Args& a) {
    if (IS_Q8) {
        const ulong off_c = row_kv * 128ul + ulong(d0);
        const ulong off_s = row_kv * 4ul + ulong(sb);
        device const char* codes = static_cast<device const char*>(IS_V ? a.p[7] : a.p[5]);
        device const half* scales = static_cast<device const half*>(IS_V ? a.p[8] : a.p[6]);
        const uint w = *reinterpret_cast<device const uint*>(codes + off_c);
        return half4(as_type<char4>(w)) * scales[off_s];
    } else {
        const ulong off = row_kv * 128ul + ulong(d0);
        device const half* raw = static_cast<device const half*>(IS_V ? a.p[2] : a.p[1]);
        const uint2 w = *reinterpret_cast<device const uint2*>(raw + off);
        return as_type<half4>(w);
    }
}

template <bool IS_Q8>
inline void poly_attn128_g3_step4(ulong r0, ulong r1, ulong r2, ulong r3, int nh_tile, uint d0, uint sb,
                                  constant Args& a, thread const float4 (&qf)[3],
                                  thread float4 (&acc0)[3], thread float (&maximum)[3], thread float (&denom)[3]) {
    float4 sc4[3];
    const float4 k0 = poly_attn128_load_k_f4<IS_Q8>(r0, d0, sb, a);
    const float4 k1 = poly_attn128_load_k_f4<IS_Q8>(r1, d0, sb, a);
    const float4 k2 = poly_attn128_load_k_f4<IS_Q8>(r2, d0, sb, a);
    const float4 k3 = poly_attn128_load_k_f4<IS_Q8>(r3, d0, sb, a);
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 3; ++hp) {
        if (hp < nh_tile) {
            sc4[hp].x = simd_sum(dot(qf[hp], k0));
            sc4[hp].y = simd_sum(dot(qf[hp], k1));
            sc4[hp].z = simd_sum(dot(qf[hp], k2));
            sc4[hp].w = simd_sum(dot(qf[hp], k3));
        } else {
            sc4[hp] = float4(-INFINITY);
        }
    }

    float keep[3];
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 3; ++hp) {
        if (hp < nh_tile) {
            const float s0 = sc4[hp].x, s1 = sc4[hp].y, s2 = sc4[hp].z, s3 = sc4[hp].w;
            const float mb = max(max(s0, s1), max(s2, s3));
            const float mn = max(maximum[hp], mb);
            const float kp = poly_attn128_safe_exp2_diff(maximum[hp], mn);
            const float w0 = poly_attn128_safe_exp2_diff(s0, mn);
            const float w1 = poly_attn128_safe_exp2_diff(s1, mn);
            const float w2 = poly_attn128_safe_exp2_diff(s2, mn);
            const float w3 = poly_attn128_safe_exp2_diff(s3, mn);
            maximum[hp] = mn;
            denom[hp] = fma(denom[hp], kp, (w0 + w1) + (w2 + w3));
            keep[hp] = kp;
            sc4[hp] = float4(w0, w1, w2, w3);
        } else {
            keep[hp] = 1.0f;
            sc4[hp] = float4(0.0f);
        }
    }

    const float4 v0 = poly_attn128_load_v_f4<IS_Q8>(r0, d0, sb, a);
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 3; ++hp) {
        if (hp < nh_tile) acc0[hp] = fma(float4(sc4[hp].x), v0, acc0[hp] * keep[hp]);
    }
    const float4 v1 = poly_attn128_load_v_f4<IS_Q8>(r1, d0, sb, a);
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 3; ++hp) {
        if (hp < nh_tile) acc0[hp] = fma(float4(sc4[hp].y), v1, acc0[hp]);
    }
    const float4 v2 = poly_attn128_load_v_f4<IS_Q8>(r2, d0, sb, a);
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 3; ++hp) {
        if (hp < nh_tile) acc0[hp] = fma(float4(sc4[hp].z), v2, acc0[hp]);
    }
    const float4 v3 = poly_attn128_load_v_f4<IS_Q8>(r3, d0, sb, a);
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 3; ++hp) {
        if (hp < nh_tile) acc0[hp] = fma(float4(sc4[hp].w), v3, acc0[hp]);
    }
}

template <bool IS_Q8>
inline void poly_attn128_g3_step1(ulong row_kv, int nh_tile, uint d0, uint sb, constant Args& a,
                                  thread const float4 (&qf)[3],
                                  thread float4 (&acc0)[3], thread float (&maximum)[3], thread float (&denom)[3]) {
    float sc[3];
    const float4 k0 = poly_attn128_load_k_f4<IS_Q8>(row_kv, d0, sb, a);
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 3; ++hp) sc[hp] = (hp < nh_tile) ? simd_sum(dot(qf[hp], k0)) : -INFINITY;
    const float4 v0 = poly_attn128_load_v_f4<IS_Q8>(row_kv, d0, sb, a);
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 3; ++hp) {
        if (hp < nh_tile) {
            const float s = sc[hp];
            const float mn = max(maximum[hp], s);
            const float kp = poly_attn128_safe_exp2_diff(maximum[hp], mn);
            const float pw = poly_attn128_safe_exp2_diff(s, mn);
            maximum[hp] = mn;
            denom[hp] = fma(denom[hp], kp, pw);
            acc0[hp] = fma(float4(pw), v0, acc0[hp] * kp);
        }
    }
}

// Kernel 1: rows == 1, per <= 3, 4 SGs = 128 threads, 0 B staticTG.
// 4-key batched online softmax (1 rescale per 4 keys; FP32 float4 Q/K dot for both Q8_0 and FP16).
template <bool IS_Q8>
kernel void poly_attention_128_g3_k4_t(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                       uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const int per_kv = a.heads / a.kv;
    const int kh = int(group.x);
    const int nh_tile = min(3, per_kv);
    const int t = int(group.y);
    const ulong head0 = ulong(t) * ulong(a.heads) + ulong(kh * per_kv);
    const long start = a.p[4] ? *static_cast<device const long*>(a.p[4]) : a.pos;
    const long own = start + long(t);
    const long lo_0 = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
    const long hi = a.whole ? (start + long(a.rows) - 1L) : own;
    const int sink_len = (a.ring <= 0) ? max(a.pfx_len, 0) : 0;
    const long n_sink = (sink_len > 0 && lo_0 > 0L) ? min(lo_0, long(sink_len)) : 0L;
    const long eff_keys = n_sink + max(hi - lo_0 + 1L, 0L);

    const int splits = max(a.stride, 1);
    long s_lo = 0L;
    long s_hi = eff_keys - 1L;
    if (splits > 1) {
        const long span = max((eff_keys + long(splits) - 1L) / long(splits), 1L);
        s_lo = long(group.z) * span;
        s_hi = min(eff_keys - 1L, s_lo + span - 1L);
        if (s_lo > s_hi) {
            if (sg == 0u && lane == 0u) {
                for (int hp = 0; hp < nh_tile; ++hp) {
                    device float* run = static_cast<device float*>(a.p[9]) +
                        ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                    run[0] = -INFINITY;
                    run[1] = 0.0f;
                }
            }
            return;
        }
    }

    const long s_cnt = s_hi - s_lo + 1L;
    const uint used = uint(clamp((s_cnt + 3L) / 4L, 1L, long(groups)));
    if (used == 1u && sg != 0u) return;

    const uint d0 = lane * 4u;
    const uint sb = lane >> 3u;
    const float sc2 = a.scale * kLog2E;
    float4 qf[3];
    float4 acc0[3];
    float maximum[3], denom[3];
    device const float* q_base = static_cast<device const float*>(a.p[0]) + head0 * 128ul;
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 3; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        qf[hp] = hp < nh_tile
            ? float4(*reinterpret_cast<device const packed_float4*>(q_base + ulong(hp) * 128ul + ulong(d0))) * sc2
            : float4(0.0f);
    }

    const long step = long(used);
    const ulong kv_u = ulong(a.kv);
    const ulong kh_u = ulong(kh);

    if (sg < used) {
        if (a.ring == 0 && n_sink == 0L) {
            long p = lo_0 + s_lo + long(sg);
            const long p_end = lo_0 + s_hi;
            const ulong row_step = ulong(step) * kv_u;
            ulong r_lin = ulong(p) * kv_u + kh_u;
            for (; p + 3L * step <= p_end; p += 4L * step) {
                poly_attn128_g3_step4<IS_Q8>(r_lin, r_lin + row_step, r_lin + 2ul * row_step, r_lin + 3ul * row_step,
                                             nh_tile, d0, sb, a, qf, acc0, maximum, denom);
                r_lin += 4ul * row_step;
            }
            for (; p <= p_end; p += step) {
                poly_attn128_g3_step1<IS_Q8>(r_lin, nh_tile, d0, sb, a, qf, acc0, maximum, denom);
                r_lin += row_step;
            }
        } else {
            long idx = s_lo + long(sg);
            for (; idx + 3L * step <= s_hi; idx += 4L * step) {
                const ulong r0 = poly_attn128_ring_row(poly_attn128_logical_pos(idx, n_sink, lo_0), a.ring) * kv_u + kh_u;
                const ulong r1 = poly_attn128_ring_row(poly_attn128_logical_pos(idx + step, n_sink, lo_0), a.ring) * kv_u + kh_u;
                const ulong r2 = poly_attn128_ring_row(poly_attn128_logical_pos(idx + 2L * step, n_sink, lo_0), a.ring) * kv_u + kh_u;
                const ulong r3 = poly_attn128_ring_row(poly_attn128_logical_pos(idx + 3L * step, n_sink, lo_0), a.ring) * kv_u + kh_u;
                poly_attn128_g3_step4<IS_Q8>(r0, r1, r2, r3, nh_tile, d0, sb, a, qf, acc0, maximum, denom);
            }
            for (; idx <= s_hi; idx += step) {
                const ulong row_kv = poly_attn128_ring_row(poly_attn128_logical_pos(idx, n_sink, lo_0), a.ring) * kv_u + kh_u;
                poly_attn128_g3_step1<IS_Q8>(row_kv, nh_tile, d0, sb, a, qf, acc0, maximum, denom);
            }
        }
    }

    if (used == 1u) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 3; ++hp) {
            if (hp < nh_tile) {
                if (splits > 1) {
                    device float* run = static_cast<device float*>(a.p[9]) +
                        ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                    if (lane == 0u) {
                        run[0] = (denom[hp] > 0.0f && isfinite(maximum[hp])) ? maximum[hp] * kLn2 : -INFINITY;
                        run[1] = denom[hp];
                    }
                    *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(acc0[hp]);
                } else {
                    device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 128ul;
                    const float inv_d = denom[hp] > 0.0f ? 1.0f / denom[hp] : 0.0f;
                    *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(acc0[hp] * inv_d);
                    if (a.p[10] && lane == 0u) {
                        device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
                        ml[0] = (denom[hp] > 0.0f && isfinite(maximum[hp])) ? maximum[hp] * kLn2 : -INFINITY;
                        ml[1] = denom[hp];
                    }
                }
            }
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 3; ++hp) {
            if (hp < nh_tile) {
                if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[hp]; l[ulong(hp) * used + sg] = denom[hp]; }
                threadgroup float* vp = v + (ulong(hp) * used + sg) * 128ul;
                *reinterpret_cast<threadgroup float4*>(vp + d0) = acc0[hp];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        float4 s0 = float4(0.0f);
        if (isfinite(top)) {
            for (uint g = 0u; g < used; ++g) {
                const float lg = l[ulong(hp) * used + g];
                const float mg = m[ulong(hp) * used + g];
                if (lg > 0.0f && isfinite(mg)) {
                    const float wg = exp2(mg - top);
                    total += lg * wg;
                    threadgroup const float* vp = v + (ulong(hp) * used + g) * 128ul;
                    s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0), wg, s0);
                }
            }
        }
        device float* run = splits > 1
            ? (static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul)
            : nullptr;
        device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 128ul;
        if (run && lane == 0u) { run[0] = (total > 0.0f && isfinite(top)) ? top * kLn2 : -INFINITY; run[1] = total; }
        else if (!run && a.p[10] && lane == 0u) {
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
            ml[0] = (total > 0.0f && isfinite(top)) ? top * kLn2 : -INFINITY;
            ml[1] = total;
        }
        const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
        if (run) *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(s0);
        else     *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(s0 * inv_t);
    }
}
template [[host_name("poly_attention_128_q8_g3_k4")]]  kernel decltype(poly_attention_128_g3_k4_t<true>)  poly_attention_128_g3_k4_t<true>;
template [[host_name("poly_attention_128_f16_g3_k4")]] kernel decltype(poly_attention_128_g3_k4_t<false>) poly_attention_128_g3_k4_t<false>;

template <bool IS_Q8>
inline void poly_attn128_r2g3_bulk_step4(ulong rk0, ulong rk1, ulong rk2, ulong rk3, int r_tile, int nh_tile, uint d0,
                                         uint sb, constant Args& a, threadgroup const float* sq,
                                         thread float4 (&acc0)[6], thread float (&maximum)[6],
                                         thread float (&denom)[6]) {
    float4 sc4[6];
    const float4 k0 = poly_attn128_load_k_f4<IS_Q8>(rk0, d0, sb, a);
    const float4 k1 = poly_attn128_load_k_f4<IS_Q8>(rk1, d0, sb, a);
    const float4 k2 = poly_attn128_load_k_f4<IS_Q8>(rk2, d0, sb, a);
    const float4 k3 = poly_attn128_load_k_f4<IS_Q8>(rk3, d0, sb, a);
#pragma clang loop unroll(full)
    for (int ri = 0; ri < 2; ++ri) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 3; ++hp) {
            const int sl = ri * 3 + hp;
            if (ri < r_tile && hp < nh_tile) {
                const float4 qv = *reinterpret_cast<threadgroup const float4*>(
                    sq + ulong(ri * nh_tile + hp) * 128ul + ulong(d0));
                sc4[sl].x = simd_sum(dot(qv, k0));
                sc4[sl].y = simd_sum(dot(qv, k1));
                sc4[sl].z = simd_sum(dot(qv, k2));
                sc4[sl].w = simd_sum(dot(qv, k3));
            } else {
                sc4[sl] = float4(-INFINITY);
            }
        }
    }

    float keep[6];
#pragma clang loop unroll(full)
    for (int ri = 0; ri < 2; ++ri) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 3; ++hp) {
            const int sl = ri * 3 + hp;
            if (ri < r_tile && hp < nh_tile) {
                const float s0 = sc4[sl].x, s1 = sc4[sl].y, s2 = sc4[sl].z, s3 = sc4[sl].w;
                const float mb = max(max(s0, s1), max(s2, s3));
                const float mn = max(maximum[sl], mb);
                const float kp = poly_attn128_safe_exp2_diff(maximum[sl], mn);
                const float w0 = poly_attn128_safe_exp2_diff(s0, mn);
                const float w1 = poly_attn128_safe_exp2_diff(s1, mn);
                const float w2 = poly_attn128_safe_exp2_diff(s2, mn);
                const float w3 = poly_attn128_safe_exp2_diff(s3, mn);
                maximum[sl] = mn;
                denom[sl] = fma(denom[sl], kp, (w0 + w1) + (w2 + w3));
                keep[sl] = kp;
                sc4[sl] = float4(w0, w1, w2, w3);
            } else {
                keep[sl] = 1.0f;
                sc4[sl] = float4(0.0f);
            }
        }
    }

    const float4 v0 = poly_attn128_load_v_f4<IS_Q8>(rk0, d0, sb, a);
#pragma clang loop unroll(full)
    for (int sl = 0; sl < 6; ++sl) acc0[sl] = fma(float4(sc4[sl].x), v0, acc0[sl] * keep[sl]);
    const float4 v1 = poly_attn128_load_v_f4<IS_Q8>(rk1, d0, sb, a);
#pragma clang loop unroll(full)
    for (int sl = 0; sl < 6; ++sl) acc0[sl] = fma(float4(sc4[sl].y), v1, acc0[sl]);
    const float4 v2 = poly_attn128_load_v_f4<IS_Q8>(rk2, d0, sb, a);
#pragma clang loop unroll(full)
    for (int sl = 0; sl < 6; ++sl) acc0[sl] = fma(float4(sc4[sl].z), v2, acc0[sl]);
    const float4 v3 = poly_attn128_load_v_f4<IS_Q8>(rk3, d0, sb, a);
#pragma clang loop unroll(full)
    for (int sl = 0; sl < 6; ++sl) acc0[sl] = fma(float4(sc4[sl].w), v3, acc0[sl]);
}

template <bool IS_Q8>
inline void poly_attn128_r2g3_masked_step1(ulong row_kv, bool ok0, bool ok1, int nh_tile, uint d0, uint sb,
                                           constant Args& a, threadgroup const float* sq,
                                           thread float4 (&acc0)[6], thread float (&maximum)[6],
                                           thread float (&denom)[6]) {
    if (!ok0 && !ok1) return;
    float sc[6];
    const float4 k0 = poly_attn128_load_k_f4<IS_Q8>(row_kv, d0, sb, a);
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 3; ++hp) {
        if (ok0 && hp < nh_tile) {
            const float4 qv = *reinterpret_cast<threadgroup const float4*>(sq + ulong(hp) * 128ul + ulong(d0));
            sc[hp] = simd_sum(dot(qv, k0));
        } else {
            sc[hp] = -INFINITY;
        }
        if (ok1 && hp < nh_tile) {
            const float4 qv = *reinterpret_cast<threadgroup const float4*>(sq + ulong(nh_tile + hp) * 128ul + ulong(d0));
            sc[3 + hp] = simd_sum(dot(qv, k0));
        } else {
            sc[3 + hp] = -INFINITY;
        }
    }
    const float4 v0 = poly_attn128_load_v_f4<IS_Q8>(row_kv, d0, sb, a);
#pragma clang loop unroll(full)
    for (int ri = 0; ri < 2; ++ri) {
        const bool ok = (ri == 0) ? ok0 : ok1;
        if (ok) {
#pragma clang loop unroll(full)
            for (int hp = 0; hp < 3; ++hp) {
                if (hp < nh_tile) {
                    const int sl = ri * 3 + hp;
                    const float s = sc[sl];
                    const float mn = max(maximum[sl], s);
                    const float kp = poly_attn128_safe_exp2_diff(maximum[sl], mn);
                    const float pw = poly_attn128_safe_exp2_diff(s, mn);
                    maximum[sl] = mn;
                    denom[sl] = fma(denom[sl], kp, pw);
                    acc0[sl] = fma(float4(pw), v0, acc0[sl] * kp);
                }
            }
        }
    }
}

// Kernel 2: rows == 2, per <= 3, 4 SGs = 128 threads, 0 B staticTG.
// 2 rows x up to 3 heads (<= 6 queries), FP32 float4 Q/K dot, 4-key batched online softmax on the strictly
// causal-safe bulk plus general tail/window/ring/sink loop.
template <bool IS_Q8>
kernel void poly_attention_128_r2g3_k4_t(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                         uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const int per_kv = a.heads / a.kv;
    const int kh = int(group.x);
    const int nh_tile = min(3, per_kv);
    const int r0 = int(group.y) * 2;
    const int r_tile = min(2, a.rows - r0);
    const long start = a.p[4] ? *static_cast<device const long*>(a.p[4]) : a.pos;

    const long own0 = start + long(r0);
    const long hi_whole = start + long(a.rows) - 1L;
    const long lo0 = a.window > 0 ? max(0L, own0 - long(a.window) + 1L) : 0L;
    const long hi0 = a.whole ? hi_whole : own0;
    const bool has_r1 = (r_tile > 1);
    const long lo1 = has_r1 ? (a.window > 0 ? max(0L, own0 + 1L - long(a.window) + 1L) : 0L) : lo0;
    const long hi1 = has_r1 ? (a.whole ? hi_whole : (own0 + 1L)) : hi0;
    const long lo_u = lo0;
    const long hi_u = has_r1 ? hi1 : hi0;
    const int sink_len = (a.ring <= 0) ? max(a.pfx_len, 0) : 0;
    const long n_sink = (sink_len > 0 && lo_u > 0L) ? min(lo_u, long(sink_len)) : 0L;
    const long eff_keys = n_sink + max(hi_u - lo_u + 1L, 0L);

    const int splits = max(a.stride, 1);
    long s_lo = 0L;
    long s_hi = eff_keys - 1L;
    if (splits > 1) {
        const long span = max((eff_keys + long(splits) - 1L) / long(splits), 1L);
        s_lo = long(group.z) * span;
        s_hi = min(eff_keys - 1L, s_lo + span - 1L);
        if (s_lo > s_hi) {
            if (sg == 0u && lane == 0u) {
                for (int ri = 0; ri < r_tile; ++ri) {
                    const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv);
                    for (int hp = 0; hp < nh_tile; ++hp) {
                        device float* run = static_cast<device float*>(a.p[9]) +
                            ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                        run[0] = -INFINITY;
                        run[1] = 0.0f;
                    }
                }
            }
            return;
        }
    }

    const long s_cnt = s_hi - s_lo + 1L;
    const uint used = uint(clamp((s_cnt + 3L) / 4L, 1L, long(groups)));
    const uint d0 = lane * 4u;
    const uint sb = lane >> 3u;
    const float sc2 = a.scale * kLog2E;

    // Stage FP32 Q in dynamic `part` (3 KiB max, 0 B staticTG) so VGPR count stays low (maxThreads=1024).
    threadgroup float* sq = part;
    const int total_slots = r_tile * nh_tile;
    for (int s_idx = int(sg); s_idx < total_slots; s_idx += int(groups)) {
        const int ri = s_idx / nh_tile;
        const int hp = s_idx - ri * nh_tile;
        const ulong h_idx = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp);
        const float4 qv = float4(*reinterpret_cast<device const packed_float4*>(
            static_cast<device const float*>(a.p[0]) + h_idx * 128ul + ulong(d0))) * sc2;
        *reinterpret_cast<threadgroup float4*>(sq + ulong(s_idx) * 128ul + ulong(d0)) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (used == 1u && sg != 0u) return;

    float4 acc0[6];
    float maximum[6], denom[6];
#pragma clang loop unroll(full)
    for (int i = 0; i < 6; ++i) {
        acc0[i] = float4(0.0f);
        maximum[i] = -INFINITY;
        denom[i] = 0.0f;
    }

    const long step = long(used);
    const ulong kv_u = ulong(a.kv);
    const ulong kh_u = ulong(kh);

    if (sg < used) {
        if (a.ring == 0 && n_sink == 0L && a.window == 0) {
            long p = lo_u + s_lo + long(sg);
            const long p_end = lo_u + s_hi;
            const long bulk_end = min(p_end, hi0);
            const ulong row_step = ulong(step) * kv_u;
            ulong r_lin = ulong(p) * kv_u + kh_u;
            for (; p + 3L * step <= bulk_end; p += 4L * step) {
                poly_attn128_r2g3_bulk_step4<IS_Q8>(r_lin, r_lin + row_step, r_lin + 2ul * row_step,
                                                    r_lin + 3ul * row_step, r_tile, nh_tile, d0, sb, a, sq, acc0,
                                                    maximum, denom);
                r_lin += 4ul * row_step;
            }
            for (; p <= p_end; p += step) {
                poly_attn128_r2g3_masked_step1<IS_Q8>(r_lin, p <= hi0, has_r1 && (p <= hi1), nh_tile, d0, sb, a, sq,
                                                      acc0, maximum, denom);
                r_lin += row_step;
            }
        } else {
            for (long idx = s_lo + long(sg); idx <= s_hi; idx += step) {
                const long pt = poly_attn128_logical_pos(idx, n_sink, lo_u);
                const ulong row_kv = poly_attn128_ring_row(pt, a.ring) * kv_u + kh_u;
                const bool is_sink = (sink_len > 0 && pt < long(sink_len));
                const bool ok0 = (pt <= hi0) && (pt >= lo0 || is_sink);
                const bool ok1 = has_r1 && (pt <= hi1) && (pt >= lo1 || is_sink);
                poly_attn128_r2g3_masked_step1<IS_Q8>(row_kv, ok0, ok1, nh_tile, d0, sb, a, sq, acc0, maximum, denom);
            }
        }
    }

    if (used == 1u) {
        for (int ri = 0; ri < r_tile; ++ri) {
            const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv);
#pragma clang loop unroll(full)
            for (int hp = 0; hp < 3; ++hp) {
                if (hp < nh_tile) {
                    const int sl = ri * 3 + hp;
                    if (splits > 1) {
                        device float* run = static_cast<device float*>(a.p[9]) +
                            ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                        if (lane == 0u) {
                            run[0] = (denom[sl] > 0.0f && isfinite(maximum[sl])) ? maximum[sl] * kLn2 : -INFINITY;
                            run[1] = denom[sl];
                        }
                        *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(acc0[sl]);
                    } else {
                        device float* out = static_cast<device float*>(a.p[3]) + (row_head0 + ulong(hp)) * 128ul;
                        const float inv_d = denom[sl] > 0.0f ? 1.0f / denom[sl] : 0.0f;
                        *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(acc0[sl] * inv_d);
                        if (a.p[10] && lane == 0u) {
                            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (row_head0 + ulong(hp));
                            ml[0] = (denom[sl] > 0.0f && isfinite(maximum[sl])) ? maximum[sl] * kLn2 : -INFINITY;
                            ml[1] = denom[sl];
                        }
                    }
                }
            }
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    for (int ri = 0; ri < r_tile; ++ri) {
        if (ri > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < used) {
#pragma clang loop unroll(full)
            for (int hp = 0; hp < 3; ++hp) {
                if (hp < nh_tile) {
                    const int sl = ri * 3 + hp;
                    if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[sl]; l[ulong(hp) * used + sg] = denom[sl]; }
                    threadgroup float* vp = v + (ulong(hp) * used + sg) * 128ul;
                    *reinterpret_cast<threadgroup float4*>(vp + d0) = acc0[sl];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv);
        for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
            float top = -INFINITY, total = 0.0f;
            for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
            float4 s0 = float4(0.0f);
            if (isfinite(top)) {
                for (uint g = 0u; g < used; ++g) {
                    const float lg = l[ulong(hp) * used + g];
                    const float mg = m[ulong(hp) * used + g];
                    if (lg > 0.0f && isfinite(mg)) {
                        const float wg = exp2(mg - top);
                        total += lg * wg;
                        threadgroup const float* vp = v + (ulong(hp) * used + g) * 128ul;
                        s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0), wg, s0);
                    }
                }
            }
            device float* run = splits > 1
                ? (static_cast<device float*>(a.p[9]) + ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul)
                : nullptr;
            device float* out = static_cast<device float*>(a.p[3]) + (row_head0 + ulong(hp)) * 128ul;
            if (run && lane == 0u) { run[0] = (total > 0.0f && isfinite(top)) ? top * kLn2 : -INFINITY; run[1] = total; }
            else if (!run && a.p[10] && lane == 0u) {
                device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (row_head0 + ulong(hp));
                ml[0] = (total > 0.0f && isfinite(top)) ? top * kLn2 : -INFINITY;
                ml[1] = total;
            }
            const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
            if (run) *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(s0);
            else     *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(s0 * inv_t);
        }
    }
}
template [[host_name("poly_attention_128_q8_r2g3_k4")]]  kernel decltype(poly_attention_128_r2g3_k4_t<true>)  poly_attention_128_r2g3_k4_t<true>;
template [[host_name("poly_attention_128_f16_r2g3_k4")]] kernel decltype(poly_attention_128_r2g3_k4_t<false>) poly_attention_128_r2g3_k4_t<false>;

// Kernels 3 & 4: Register-resident simdgroup_matrix Flash-Decode for dim == 128, per <= 3, rows in [3..8].
// mma16 (BM=16, rows 3..5): staticTG = 15,936 B (<= 15,952 B -> 2 TGs/core on Apple M4).
// mma24 (BM=24, rows 6..8): staticTG = 19,168 B (<= 19,184 B).
// Uses race-free SP_sm union (all SGs read SP_sm.s into thread-local pv_buf, barrier, then write SP_sm.p) and
// aliases pos_sm[32] with tmp_o[4][8][8] across disjoint phases.
template <bool IS_Q8, int BM>
kernel void poly_attention_128_mma_t(constant Args& a [[buffer(0)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM_TILES = BM / 8;
    constexpr int BN = 32;
    constexpr int STR = 132;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;

    threadgroup half Q_sm[BM][STR];
    threadgroup half KV_sm[BN][STR];
    threadgroup union {
        float s[BM][BN];
        half p[BM][BN];
    } SP_sm;
    threadgroup union {
        float tmp_o[4][8][8];
        long pos_sm[BN];
    } scratch_u;
    threadgroup float m_sm[BM];
    threadgroup float l_sm[BM];
    threadgroup float alpha_sm[BM];

    const uint tid = sg * 32u + lane;
    const uint d0 = lane * 4u;
    const uint sb = lane >> 3u;
    const int per_kv = a.heads / a.kv;
    const int kh = int(group.x);
    const int total_q = a.rows * per_kv;
    const long start = a.p[4] ? *static_cast<device const long*>(a.p[4]) : a.pos;
    const long lo_0 = a.window > 0 ? max(0L, start - long(a.window) + 1L) : 0L;
    const long hi_all = start + long(a.rows) - 1L;
    const int sink_len = (a.ring <= 0) ? max(a.pfx_len, 0) : 0;
    const long n_sink = (sink_len > 0 && lo_0 > 0L) ? min(lo_0, long(sink_len)) : 0L;
    const long eff_keys = n_sink + max(hi_all - lo_0 + 1L, 0L);

    const int splits = max(a.stride, 1);
    long s_lo = 0L;
    long s_hi = eff_keys - 1L;
    if (splits > 1) {
        const long raw_span = (eff_keys + long(splits) - 1L) / long(splits);
        const long span = max((raw_span + 31L) & ~31L, 32L);
        s_lo = long(group.z) * span;
        s_hi = min(eff_keys - 1L, s_lo + span - 1L);
        if (s_lo > s_hi) {
            if (int(tid) < total_q) {
                const int r = int(tid) / per_kv;
                const int hp = int(tid) - r * per_kv;
                const ulong h_idx = ulong(r) * ulong(a.heads) + ulong(kh * per_kv + hp);
                device float* run = static_cast<device float*>(a.p[9]) +
                    (h_idx * ulong(splits) + ulong(group.z)) * 130ul;
                run[0] = -INFINITY;
                run[1] = 0.0f;
            }
            return;
        }
    }

    // Load Q into Q_sm[BM][STR] (raw FP16; scale applied in FP32 during softmax).
    for (int q_idx = int(sg); q_idx < BM; q_idx += 4) {
        if (q_idx < total_q) {
            const int r = q_idx / per_kv;
            const int hp = q_idx - r * per_kv;
            const ulong h_idx = ulong(r) * ulong(a.heads) + ulong(kh * per_kv + hp);
            const float4 qv = float4(*reinterpret_cast<device const packed_float4*>(
                static_cast<device const float*>(a.p[0]) + h_idx * 128ul + ulong(d0)));
            *reinterpret_cast<threadgroup half4*>(&Q_sm[q_idx][d0]) = half4(qv);
        } else {
            *reinterpret_cast<threadgroup half4*>(&Q_sm[q_idx][d0]) = half4(0.0h);
        }
    }
    if (tid < uint(BM)) {
        m_sm[tid] = -INFINITY;
        l_sm[tid] = 0.0f;
        alpha_sm[tid] = 1.0f;
    }

    simdgroup_matrix<float, 8, 8> acc_o[BM_TILES][4];
#pragma clang loop unroll(full)
    for (int mt = 0; mt < BM_TILES; ++mt) {
#pragma clang loop unroll(full)
        for (int dt = 0; dt < 4; ++dt) {
            acc_o[mt][dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong kv_u = ulong(a.kv);
    const ulong kh_u = ulong(kh);
    const float sc2 = a.scale * kLog2E;

    for (long tile_lo = s_lo; tile_lo <= s_hi; tile_lo += long(BN)) {
        const int tile_n = int(min(long(BN), s_hi - tile_lo + 1L));

        // Phase 1a: Load 32 K rows into KV_sm[32][STR] and record logical key positions in scratch_u.pos_sm[32].
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            const int kr = int(sg) + j * 4;
            if (kr < tile_n) {
                const long pt = poly_attn128_logical_pos(tile_lo + long(kr), n_sink, lo_0);
                if (lane == 0u) scratch_u.pos_sm[kr] = pt;
                const ulong row_kv = poly_attn128_ring_row(pt, a.ring) * kv_u + kh_u;
                *reinterpret_cast<threadgroup half4*>(&KV_sm[kr][d0]) =
                    poly_attn128_load_kv_h4<IS_Q8, false>(row_kv, d0, sb, a);
            } else {
                if (lane == 0u) scratch_u.pos_sm[kr] = -1L;
                *reinterpret_cast<threadgroup half4*>(&KV_sm[kr][d0]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1b: S = Q * K^T (BM x 32); hoist mk loads across BM_TILES (2x-3x fewer K TG loads).
        simdgroup_matrix<float, 8, 8> s_acc[BM_TILES];
#pragma clang loop unroll(full)
        for (int mt = 0; mt < BM_TILES; ++mt) {
            s_acc[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
#pragma clang loop unroll(full)
        for (int d = 0; d < 128; d += 8) {
            simdgroup_matrix<half, 8, 8> mk;
            simdgroup_load(mk, &KV_sm[sg * 8u][d], STR, ulong2(0, 0), true);
#pragma clang loop unroll(full)
            for (int mt = 0; mt < BM_TILES; ++mt) {
                simdgroup_matrix<half, 8, 8> mq;
                simdgroup_load(mq, &Q_sm[mt * 8][d], STR, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(s_acc[mt], mq, mk, s_acc[mt]);
            }
        }
#pragma clang loop unroll(full)
        for (int mt = 0; mt < BM_TILES; ++mt) {
            simdgroup_store(s_acc[mt], &SP_sm.s[mt * 8][sg * 8u], BN, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Race-free FP32 online softmax over SP_sm.s -> pv_buf -> barrier -> SP_sm.p.
        const long pt_lane = scratch_u.pos_sm[lane];
        const bool in_tile = (int(lane) < tile_n);
        const bool is_sink_lane = (sink_len > 0 && pt_lane >= 0L && pt_lane < long(sink_len));
        half pv_buf[BM_TILES * 2];
#pragma clang loop unroll(full)
        for (int k = 0; k < BM_TILES * 2; ++k) {
            const int q_idx = int(sg) + k * 4;
            half pv = half(0.0h);
            if (q_idx < total_q) {
                const int r = q_idx / per_kv;
                const long own_r = start + long(r);
                const long lo_r = a.window > 0 ? max(0L, own_r - long(a.window) + 1L) : 0L;
                const long hi_r = a.whole ? hi_all : own_r;
                const bool valid = in_tile && (pt_lane <= hi_r) && ((pt_lane >= lo_r) || is_sink_lane);
                const float sc = valid ? (SP_sm.s[q_idx][lane] * sc2) : -INFINITY;
                const float m_tile = simd_max(sc);
                float alpha_o = 1.0f;
                if (isfinite(m_tile)) {
                    const float m_old = m_sm[q_idx];
                    const float m_new = max(m_old, m_tile);
                    const float alpha_l = poly_attn128_safe_exp2_diff(m_old, m_new);
                    alpha_o = (m_old == -INFINITY) ? 1.0f : alpha_l;
                    const float w = poly_attn128_safe_exp2_diff(sc, m_new);
                    const float l_tile = simd_sum(w);
                    if (lane == 0u) {
                        m_sm[q_idx] = m_new;
                        l_sm[q_idx] = fma(l_sm[q_idx], alpha_l, l_tile);
                    }
                    pv = half(w);
                }
                if (lane == 0u) alpha_sm[q_idx] = alpha_o;
            } else {
                if (lane == 0u) alpha_sm[q_idx] = 1.0f;
            }
            pv_buf[k] = pv;
        }

        // All SGs finish reading SP_sm.s and scratch_u.pos_sm before ANY SG writes SP_sm.p or uses tmp_o.
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int k = 0; k < BM_TILES * 2; ++k) {
            const int q_idx = int(sg) + k * 4;
            SP_sm.p[q_idx][lane] = pv_buf[k];
        }

        // Load 32 V rows into KV_sm[32][STR] before the shared barrier into Phase 3.
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            const int kr = int(sg) + j * 4;
            if (kr < tile_n) {
                const long pt = poly_attn128_logical_pos(tile_lo + long(kr), n_sink, lo_0);
                const ulong row_kv = poly_attn128_ring_row(pt, a.ring) * kv_u + kh_u;
                *reinterpret_cast<threadgroup half4*>(&KV_sm[kr][d0]) =
                    poly_attn128_load_kv_h4<IS_Q8, true>(row_kv, d0, sb, a);
            } else {
                *reinterpret_cast<threadgroup half4*>(&KV_sm[kr][d0]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3a: Rare-rescale acc_o (via SG-private tmp_o) with full RAW + WAR simdgroup_barriers.
        const uint rr0 = lane >> 3u;
        const uint rr1 = (lane + 32u) >> 3u;
        const uint cc0 = lane & 7u;
#pragma clang loop unroll(full)
        for (int mt = 0; mt < BM_TILES; ++mt) {
            bool need_rs = false;
#pragma clang loop unroll(full)
            for (int r_i = 0; r_i < 8; ++r_i) {
                if (alpha_sm[mt * 8 + r_i] != 1.0f) need_rs = true;
            }
            if (need_rs) {
                const float a0 = alpha_sm[mt * 8 + int(rr0)];
                const float a1 = alpha_sm[mt * 8 + int(rr1)];
#pragma clang loop unroll(full)
                for (int dt = 0; dt < 4; ++dt) {
                    simdgroup_store(acc_o[mt][dt], &scratch_u.tmp_o[sg][0][0], 8, ulong2(0, 0), false);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    scratch_u.tmp_o[sg][rr0][cc0] *= a0;
                    scratch_u.tmp_o[sg][rr1][cc0] *= a1;
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(acc_o[mt][dt], &scratch_u.tmp_o[sg][0][0], 8, ulong2(0, 0), false);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Phase 3b: acc_o += P * V (each SG owns 32 cols of D=128); hoist mv loads across BM_TILES.
#pragma clang loop unroll(full)
        for (int kt = 0; kt < 4; ++kt) {
            simdgroup_matrix<half, 8, 8> mp[BM_TILES];
#pragma clang loop unroll(full)
            for (int mt = 0; mt < BM_TILES; ++mt) {
                simdgroup_load(mp[mt], &SP_sm.p[mt * 8][kt * 8], BN, ulong2(0, 0), false);
            }
#pragma clang loop unroll(full)
            for (int dt = 0; dt < 4; ++dt) {
                simdgroup_matrix<half, 8, 8> mv;
                simdgroup_load(mv, &KV_sm[kt * 8][int(sg) * 32 + dt * 8], STR, ulong2(0, 0), false);
#pragma clang loop unroll(full)
                for (int mt = 0; mt < BM_TILES; ++mt) {
                    simdgroup_multiply_accumulate(acc_o[mt][dt], mp[mt], mv, acc_o[mt][dt]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 4: Store normalized output (+ optional ml_out) when splits == 1, or split-K partial to a.p[9].
    const uint rr0 = lane >> 3u;
    const uint rr1 = (lane + 32u) >> 3u;
    const uint cc0 = lane & 7u;
    for (int mt = 0; mt < BM_TILES; ++mt) {
        const int q0 = mt * 8 + int(rr0);
        const int q1 = mt * 8 + int(rr1);
        for (int dt = 0; dt < 4; ++dt) {
            simdgroup_store(acc_o[mt][dt], &scratch_u.tmp_o[sg][0][0], 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint d_col = sg * 32u + uint(dt) * 8u + cc0;
            if (q0 < total_q) {
                const int row0 = q0 / per_kv;
                const int hp0 = q0 - row0 * per_kv;
                const ulong h_idx0 = ulong(row0) * ulong(a.heads) + ulong(kh * per_kv + hp0);
                const float l0 = l_sm[q0];
                const float val0 = scratch_u.tmp_o[sg][rr0][cc0];
                if (splits > 1) {
                    device float* run = static_cast<device float*>(a.p[9]) +
                        (h_idx0 * ulong(splits) + ulong(group.z)) * 130ul;
                    run[2u + d_col] = (l0 > 0.0f) ? val0 : 0.0f;
                    if (d_col == 0u) {
                        run[0] = (l0 > 0.0f && isfinite(m_sm[q0])) ? (m_sm[q0] * kLn2) : -INFINITY;
                        run[1] = l0;
                    }
                } else {
                    device float* out = static_cast<device float*>(a.p[3]) + h_idx0 * 128ul;
                    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
                    out[d_col] = val0 * inv_l0;
                    if (a.p[10] && d_col == 0u) {
                        device float* ml = static_cast<device float*>(a.p[10]) + 2ul * h_idx0;
                        ml[0] = (l0 > 0.0f && isfinite(m_sm[q0])) ? (m_sm[q0] * kLn2) : -INFINITY;
                        ml[1] = l0;
                    }
                }
            }
            if (q1 < total_q) {
                const int row1 = q1 / per_kv;
                const int hp1 = q1 - row1 * per_kv;
                const ulong h_idx1 = ulong(row1) * ulong(a.heads) + ulong(kh * per_kv + hp1);
                const float l1 = l_sm[q1];
                const float val1 = scratch_u.tmp_o[sg][rr1][cc0];
                if (splits > 1) {
                    device float* run = static_cast<device float*>(a.p[9]) +
                        (h_idx1 * ulong(splits) + ulong(group.z)) * 130ul;
                    run[2u + d_col] = (l1 > 0.0f) ? val1 : 0.0f;
                    if (d_col == 0u) {
                        run[0] = (l1 > 0.0f && isfinite(m_sm[q1])) ? (m_sm[q1] * kLn2) : -INFINITY;
                        run[1] = l1;
                    }
                } else {
                    device float* out = static_cast<device float*>(a.p[3]) + h_idx1 * 128ul;
                    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
                    out[d_col] = val1 * inv_l1;
                    if (a.p[10] && d_col == 0u) {
                        device float* ml = static_cast<device float*>(a.p[10]) + 2ul * h_idx1;
                        ml[0] = (l1 > 0.0f && isfinite(m_sm[q1])) ? (m_sm[q1] * kLn2) : -INFINITY;
                        ml[1] = l1;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
template [[host_name("poly_attention_128_q8_mma16")]]  kernel decltype(poly_attention_128_mma_t<true, 16>)  poly_attention_128_mma_t<true, 16>;
template [[host_name("poly_attention_128_f16_mma16")]] kernel decltype(poly_attention_128_mma_t<false, 16>) poly_attention_128_mma_t<false, 16>;
template [[host_name("poly_attention_128_q8_mma24")]]  kernel decltype(poly_attention_128_mma_t<true, 24>)  poly_attention_128_mma_t<true, 24>;
template [[host_name("poly_attention_128_f16_mma24")]] kernel decltype(poly_attention_128_mma_t<false, 24>) poly_attention_128_mma_t<false, 24>;

// One-shot Q8_0 -> FP16 KV pre-dequantize kernel for dim == 256 linear contiguous caches.
// Expects a.p[1]=k_out, a.p[2]=v_out, a.p[5]=k_codes, a.p[6]=k_scales, a.p[7]=v_codes, a.p[8]=v_scales,
// a.pos=k_len, a.kv=n_kv (8 Q8_0 blocks of 32 int8 + 1 half scale per 256-dim KV head; row_kv = key_pos * kv + kh).
kernel void poly_dequant_q8_kv_256_f16(constant Args& a [[buffer(0)]],
                                       uint gid [[thread_position_in_grid]]) {
    const ulong total_blocks = ulong(a.pos) * ulong(a.kv) * 8ul;
    const ulong blk = ulong(gid);
    if (blk >= total_blocks) return;
    const ulong off = blk << 5;
    device const char* k_codes = static_cast<device const char*>(a.p[5]);
    device const half* k_scales = static_cast<device const half*>(a.p[6]);
    device const char* v_codes = static_cast<device const char*>(a.p[7]);
    device const half* v_scales = static_cast<device const half*>(a.p[8]);
    device half* k_out = static_cast<device half*>(a.p[1]);
    device half* v_out = static_cast<device half*>(a.p[2]);
    {
        const float sc = float(k_scales[blk]);
        const uint4 raw0 = *reinterpret_cast<device const uint4*>(k_codes + off);
        const uint4 raw1 = *reinterpret_cast<device const uint4*>(k_codes + off + 16ul);
        device half4* dst = reinterpret_cast<device half4*>(k_out + off);
        dst[0] = half4(float4(as_type<char4>(raw0.x)) * sc);
        dst[1] = half4(float4(as_type<char4>(raw0.y)) * sc);
        dst[2] = half4(float4(as_type<char4>(raw0.z)) * sc);
        dst[3] = half4(float4(as_type<char4>(raw0.w)) * sc);
        dst[4] = half4(float4(as_type<char4>(raw1.x)) * sc);
        dst[5] = half4(float4(as_type<char4>(raw1.y)) * sc);
        dst[6] = half4(float4(as_type<char4>(raw1.z)) * sc);
        dst[7] = half4(float4(as_type<char4>(raw1.w)) * sc);
    }
    {
        const float sc = float(v_scales[blk]);
        const uint4 raw0 = *reinterpret_cast<device const uint4*>(v_codes + off);
        const uint4 raw1 = *reinterpret_cast<device const uint4*>(v_codes + off + 16ul);
        device half4* dst = reinterpret_cast<device half4*>(v_out + off);
        dst[0] = half4(float4(as_type<char4>(raw0.x)) * sc);
        dst[1] = half4(float4(as_type<char4>(raw0.y)) * sc);
        dst[2] = half4(float4(as_type<char4>(raw0.z)) * sc);
        dst[3] = half4(float4(as_type<char4>(raw0.w)) * sc);
        dst[4] = half4(float4(as_type<char4>(raw1.x)) * sc);
        dst[5] = half4(float4(as_type<char4>(raw1.y)) * sc);
        dst[6] = half4(float4(as_type<char4>(raw1.z)) * sc);
        dst[7] = half4(float4(as_type<char4>(raw1.w)) * sc);
    }
}

// Low-VGPR 1x-KV-read GQA-8 decode kernel for dim == 256, Q8_0, rows == 1, ring == 0, per % 8 == 0.
// Grid: {kv * (per / 8), 1, splits}, Threads: 128 (4 SGs x 32 lanes).
// Each SG owns 2 Q heads (~38 VGPRs, zero spill); all 4 SGs cooperatively load a 16-key raw Q8_0 K tile
// (then V tile) into 4,352 B TGSM (kv_c[16][32] + kv_s[16][8]) for 1x DRAM read and FP32-exact dequant across
// all 8 Q heads, with 1 acc rescale/16 keys.
kernel void poly_attention_256_q8_g8(constant Args& a [[buffer(0)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    threadgroup uint2 kv_c[16][32];     // 4,096 B (raw Q8_0 int8 codes, 8-byte aligned)
    threadgroup half  kv_s[16][8];      // 256 B   (raw Q8_0 half scales)
    threadgroup float w_sm[4][2][16];   // 512 B   (SG-private softmax scores/weights; keeps VGPRs low & spill-free)

    const int per_kv = a.heads / a.kv;
    const int n_gqa = per_kv >> 3;
    const int kh = int(group.x) / n_gqa;
    const ulong head0 = ulong(group.x) * 8ul;
    const ulong h0 = head0 + ulong(sg) * 2ul;
    const ulong h1 = h0 + 1ul;

    const long start = a.p[4] ? *static_cast<device const long*>(a.p[4]) : a.pos;
    const long own = start;
    long lo = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
    long hi = a.whole ? (start + long(a.rows) - 1L) : own;
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + long(splits)) / long(splits), 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1L);
        lo = first;
        if (lo > hi) {
            if (lane == 0u) {
                device float* run0 = static_cast<device float*>(a.p[9]) +
                    (h0 * ulong(splits) + ulong(group.z)) * 258ul;
                run0[0] = -INFINITY;
                run0[1] = 0.0f;
                device float* run1 = static_cast<device float*>(a.p[9]) +
                    (h1 * ulong(splits) + ulong(group.z)) * 258ul;
                run1[0] = -INFINITY;
                run1[1] = 0.0f;
            }
            return;
        }
    }

    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;
    const float sc2 = a.scale * kLog2E;

    device const float* qp0 = static_cast<device const float*>(a.p[0]) + h0 * 256ul + ulong(d0);
    device const float* qp1 = static_cast<device const float*>(a.p[0]) + h1 * 256ul + ulong(d0);
    const float4 q0_a = float4(*reinterpret_cast<device const packed_float4*>(qp0))      * sc2;
    const float4 q0_b = float4(*reinterpret_cast<device const packed_float4*>(qp0 + 4u)) * sc2;
    const float4 q1_a = float4(*reinterpret_cast<device const packed_float4*>(qp1))      * sc2;
    const float4 q1_b = float4(*reinterpret_cast<device const packed_float4*>(qp1 + 4u)) * sc2;

    float4 acc0_a = float4(0.0f), acc0_b = float4(0.0f);
    float4 acc1_a = float4(0.0f), acc1_b = float4(0.0f);
    float max0 = -INFINITY, den0 = 0.0f;
    float max1 = -INFINITY, den1 = 0.0f;

    device const char* kc = static_cast<device const char*>(a.p[5]);
    device const half* ks = static_cast<device const half*>(a.p[6]);
    device const char* vc = static_cast<device const char*>(a.p[7]);
    device const half* vs = static_cast<device const half*>(a.p[8]);
    const ulong kv_u = ulong(a.kv);
    const ulong kh_u = ulong(kh);

    for (long p0 = lo; p0 <= hi; p0 += 16L) {
        const uint n_tile = uint(min(16L, hi - p0 + 1L));

        // Step 1: Cooperative raw Q8_0 K load -> kv_c/kv_s[0..n_tile-1] (1x DRAM read across 8 Q heads).
        for (uint t = sg; t < n_tile; t += 4u) {
            const ulong row_kv = ulong(p0 + long(t)) * kv_u + kh_u;
            const ulong off_c = row_kv * 256ul + ulong(d0);
            const ulong off_s = row_kv * 8ul + ulong(sb);
            kv_c[t][lane] = *reinterpret_cast<device const uint2*>(kc + off_c);
            if ((lane & 3u) == 0u) kv_s[t][sb] = ks[off_s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: 2 Q heads/SG FP32-exact scores + tile-level online softmax (1 acc rescale per 16 keys).
        float tile_max0 = max0;
        float tile_max1 = max1;
        for (uint t = 0u; t < n_tile; ++t) {
            const uint2 kw = kv_c[t][lane];
            const float ksc = float(kv_s[t][sb]);
            const float4 k_a = float4(as_type<char4>(kw.x)) * ksc;
            const float4 k_b = float4(as_type<char4>(kw.y)) * ksc;
            const float sc0 = simd_sum(dot(q0_a, k_a) + dot(q0_b, k_b));
            const float sc1 = simd_sum(dot(q1_a, k_a) + dot(q1_b, k_b));
            if (lane == 0u) {
                w_sm[sg][0][t] = sc0;
                w_sm[sg][1][t] = sc1;
            }
            tile_max0 = max(tile_max0, sc0);
            tile_max1 = max(tile_max1, sc1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float kp0 = (max0 == -INFINITY || !isfinite(tile_max0)) ? 0.0f : exp2(max0 - tile_max0);
        const float kp1 = (max1 == -INFINITY || !isfinite(tile_max1)) ? 0.0f : exp2(max1 - tile_max1);
        acc0_a *= kp0; acc0_b *= kp0; den0 *= kp0; max0 = tile_max0;
        acc1_a *= kp1; acc1_b *= kp1; den1 *= kp1; max1 = tile_max1;

        float wt0_lane = 0.0f;
        float wt1_lane = 0.0f;
        if (lane < n_tile) {
            const float d0_s = w_sm[sg][0][lane] - max0;
            const float d1_s = w_sm[sg][1][lane] - max1;
            wt0_lane = isfinite(d0_s) ? exp2(d0_s) : 0.0f;
            wt1_lane = isfinite(d1_s) ? exp2(d1_s) : 0.0f;
            w_sm[sg][0][lane] = wt0_lane;
            w_sm[sg][1][lane] = wt1_lane;
        }
        den0 += simd_sum(wt0_lane);
        den1 += simd_sum(wt1_lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 3: Cooperative raw Q8_0 V load -> overwrite kv_c/kv_s[0..n_tile-1] (1x DRAM read).
        for (uint t = sg; t < n_tile; t += 4u) {
            const ulong row_kv = ulong(p0 + long(t)) * kv_u + kh_u;
            const ulong off_c = row_kv * 256ul + ulong(d0);
            const ulong off_s = row_kv * 8ul + ulong(sb);
            kv_c[t][lane] = *reinterpret_cast<device const uint2*>(vc + off_c);
            if ((lane & 3u) == 0u) kv_s[t][sb] = vs[off_s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 4: Accumulate FP32-exact weighted V into acc0 / acc1.
        for (uint t = 0u; t < n_tile; ++t) {
            const uint2 vw = kv_c[t][lane];
            const float vsc = float(kv_s[t][sb]);
            const float4 v_a = float4(as_type<char4>(vw.x)) * vsc;
            const float4 v_b = float4(as_type<char4>(vw.y)) * vsc;
            const float wt0 = w_sm[sg][0][t];
            const float wt1 = w_sm[sg][1][t];
            acc0_a = fma(float4(wt0), v_a, acc0_a);
            acc0_b = fma(float4(wt0), v_b, acc0_b);
            acc1_a = fma(float4(wt1), v_a, acc1_a);
            acc1_b = fma(float4(wt1), v_b, acc1_b);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (splits > 1) {
        device float* run0 = static_cast<device float*>(a.p[9]) +
            (h0 * ulong(splits) + ulong(group.z)) * 258ul;
        if (lane == 0u) {
            run0[0] = (den0 > 0.0f && isfinite(max0)) ? (max0 * kLn2) : -INFINITY;
            run0[1] = den0;
        }
        *reinterpret_cast<device packed_float4*>(run0 + 2u + d0)      = packed_float4(acc0_a);
        *reinterpret_cast<device packed_float4*>(run0 + 2u + d0 + 4u) = packed_float4(acc0_b);

        device float* run1 = static_cast<device float*>(a.p[9]) +
            (h1 * ulong(splits) + ulong(group.z)) * 258ul;
        if (lane == 0u) {
            run1[0] = (den1 > 0.0f && isfinite(max1)) ? (max1 * kLn2) : -INFINITY;
            run1[1] = den1;
        }
        *reinterpret_cast<device packed_float4*>(run1 + 2u + d0)      = packed_float4(acc1_a);
        *reinterpret_cast<device packed_float4*>(run1 + 2u + d0 + 4u) = packed_float4(acc1_b);
    } else {
        device float* out0 = static_cast<device float*>(a.p[3]) + h0 * 256ul;
        const float inv0 = den0 > 0.0f ? (1.0f / den0) : 0.0f;
        *reinterpret_cast<device packed_float4*>(out0 + d0)      = packed_float4(acc0_a * inv0);
        *reinterpret_cast<device packed_float4*>(out0 + d0 + 4u) = packed_float4(acc0_b * inv0);
        if (a.p[10] && lane == 0u) {
            device float* ml0 = static_cast<device float*>(a.p[10]) + 2ul * h0;
            ml0[0] = (den0 > 0.0f && isfinite(max0)) ? (max0 * kLn2) : -INFINITY;
            ml0[1] = den0;
        }

        device float* out1 = static_cast<device float*>(a.p[3]) + h1 * 256ul;
        const float inv1 = den1 > 0.0f ? (1.0f / den1) : 0.0f;
        *reinterpret_cast<device packed_float4*>(out1 + d0)      = packed_float4(acc1_a * inv1);
        *reinterpret_cast<device packed_float4*>(out1 + d0 + 4u) = packed_float4(acc1_b * inv1);
        if (a.p[10] && lane == 0u) {
            device float* ml1 = static_cast<device float*>(a.p[10]) + 2ul * h1;
            ml1[0] = (den1 > 0.0f && isfinite(max1)) ? (max1 * kLn2) : -INFINITY;
            ml1[1] = den1;
        }
    }
}
