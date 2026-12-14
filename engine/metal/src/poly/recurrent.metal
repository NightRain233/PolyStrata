#include <metal_stdlib>
using namespace metal;
struct Args { device float* p[11]; ulong stride; int dim,heads,keys,rows; float eps; uint snaps; int snap_fmt, pad; };
inline float warp_sum(float v) { for(uint k=16;k;k>>=1) v+=simd_shuffle_xor(v,k);return v; }
inline ushort rec_snap_pack_bf16(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}
inline ushort rec_snap_pack_f16(float v, thread bool& ovf) {
    if (!(v >= -65504.0f && v <= 65504.0f)) {
        ovf = true;
        v = isnan(v) ? 0.0f : (v > 0.0f ? 65504.0f : -65504.0f);
    }
    return as_type<ushort>(half(v));
}
inline void rec_snap_mark_ovf(device float* ovf_ptr) {
    if (ovf_ptr) {
        atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(ovf_ptr), 1u, memory_order_relaxed);
    }
}
kernel void poly_gdn_norm(constant Args& a [[buffer(0)]],uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    ulong row_n=ulong(2*a.keys+a.heads)*a.dim;
    device float* q=a.p[0]+(head/a.keys)*row_n+(head%a.keys)*a.dim;
    device float* k=q+a.keys*a.dim;
    float qs=0,ks=0;
    for(int i=lane;i<a.dim;i+=32) { qs+=q[i]*q[i];ks+=k[i]*k[i]; }
    float qi=rsqrt(warp_sum(qs)+a.eps)*rsqrt(float(a.dim)),ki=rsqrt(warp_sum(ks)+a.eps);
    for(int i=lane;i<a.dim;i+=32) { q[i]*=qi;k[i]*=ki; }
}
kernel void poly_gdn_gates(constant Args& a [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    if(i>=uint(a.rows*a.heads)) return;
    float g=a.p[1][i]+a.p[3][i%a.heads];
    a.p[1][i]=exp((g>20?g:log(1.0f+exp(g)))*a.p[4][i%a.heads]);
    a.p[2][i]=1.0f/(1.0f+exp(-a.p[2][i]));
}
kernel void poly_gdn_state(constant Args& a [[buffer(0)]],uint col [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    int h=col/a.dim,j=col%a.dim,hk=h%a.keys;
    ulong keys=ulong(a.keys)*a.dim,inner=ulong(a.heads)*a.dim,mine=ulong(col)*a.dim;
    float state[8];
    for(int i=lane;i<a.dim;i+=32) state[i/32]=a.p[5][mine+i];
    for(int row=0;row<a.rows;++row) {
        device const float* x=a.p[0]+ulong(row)*(2*keys+inner);
        device const float* q=x+hk*a.dim; device const float* k=q+keys;
        float decay=a.p[1][row*a.heads+h],sk=0;
        for(int i=lane;i<a.dim;i+=32) sk+=state[i/32]*decay*k[i];
        float delta=(x[2*keys+h*a.dim+j]-warp_sum(sk))*a.p[2][row*a.heads+h],o=0;
        bool save=a.p[9] && row<32 && ((a.snaps>>row)&1u);
        ulong snap_at=save?ulong(popcount(a.snaps&((1u<<row)-1)))*a.stride+mine:0;
        bool ovf = false;
        for(int i=lane;i<a.dim;i+=32) {
            float v=state[i/32]*decay+k[i]*delta; state[i/32]=v;o+=v*q[i];
            if(save) {
                if (a.snap_fmt == 0) a.p[9][snap_at+i]=v;
                else if (a.snap_fmt == 1) reinterpret_cast<device ushort*>(a.p[9])[snap_at+i] = rec_snap_pack_f16(v, ovf);
                else reinterpret_cast<device ushort*>(a.p[9])[snap_at+i] = rec_snap_pack_bf16(v);
            }
        }
        if (ovf) rec_snap_mark_ovf(a.p[10]);
        o=warp_sum(o); if(!lane) a.p[8][ulong(row)*inner+h*a.dim+j]=o;
    }
    for(int i=lane;i<a.dim;i+=32) a.p[5][mine+i]=state[i/32];
}
// poly_gdn_state for a prompt batch, heads of D values (after metal/kernels/gdn_prompt.metal's gdn_scan_r): a lane to
// each column of a head's state and IB SIMD groups to its rows, D / IB of them in each lane's registers.  A row's
// three dots (S k, S q of the old state, and k q) are summed over the groups through threadgroup memory, double
// buffered so that a row takes one barrier; the output is decay (S q) + delta (k q), which is S_new q.  The rows' q, k
// (the head's key head's), v, decay and beta are staged TB rows at a time instead of read again by every column.
// grid: heads * D / 32 threadgroups of IB * 32 (a threadgroup's 32 columns lie in one head).
template<int D,int IB,int TB>
kernel void poly_gdn_scan(constant Args& a [[buffer(0)]],uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr int R=D/IB,R4=R/4;
    threadgroup float4 qs[TB][D/4],ks[TB][D/4];
    threadgroup float4 red[2][IB][32];
    threadgroup float vs[TB][32];
    threadgroup float2 gb[TB];
    const uint c0=tg*32,col=c0+lane,h=c0/D;
    const int hk=int(h)%a.keys,i0=int(sg)*R;
    const ulong keys=ulong(a.keys)*D,inner=ulong(a.heads)*D,row_n=2*keys+inner,mine=ulong(col)*D+i0;
    float st[R];
#pragma clang loop unroll(full)
    for(int i=0;i<R;++i) st[i]=a.p[5][mine+i];
    for(int r0=0;r0<a.rows;r0+=TB) {
        const int nb=min(TB,a.rows-r0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(int idx=tid;idx<nb*(D/4);idx+=IB*32) {
            const int t=idx/(D/4),w=idx%(D/4);
            device const float4* x=reinterpret_cast<device const float4*>(a.p[0]+ulong(r0+t)*row_n+ulong(hk)*D);
            qs[t][w]=x[w];ks[t][w]=x[keys/4+w];
        }
        for(int idx=tid;idx<nb*32;idx+=IB*32) {
            const int t=idx/32,c=idx%32,row=r0+t;
            vs[t][c]=a.p[0][ulong(row)*row_n+2*keys+c0+c];
            if(!c) gb[t]=float2(a.p[1][row*a.heads+h],a.p[2][row*a.heads+h]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(int t=0;t<nb;++t) {
            const int row=r0+t,slot=row&1;
            float ka=0,qa=0,kq=0;
#pragma clang loop unroll(full)
            for(int w=0;w<R4;++w) {
                const float4 k4=ks[t][i0/4+w],q4=qs[t][i0/4+w];
                ka=fma(st[4*w],k4.x,ka);ka=fma(st[4*w+1],k4.y,ka);ka=fma(st[4*w+2],k4.z,ka);ka=fma(st[4*w+3],k4.w,ka);
                qa=fma(st[4*w],q4.x,qa);qa=fma(st[4*w+1],q4.y,qa);qa=fma(st[4*w+2],q4.z,qa);qa=fma(st[4*w+3],q4.w,qa);
                kq=fma(k4.x,q4.x,kq);kq=fma(k4.y,q4.y,kq);kq=fma(k4.z,q4.z,kq);kq=fma(k4.w,q4.w,kq);
            }
            red[slot][sg][lane]=float4(ka,qa,kq,0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float4 s=red[slot][0][lane];
#pragma clang loop unroll(full)
            for(int b=1;b<IB;++b) s+=red[slot][b][lane];
            const float decay=gb[t].x,delta=(vs[t][lane]-decay*s.x)*gb[t].y;
            if(!sg) a.p[8][ulong(row)*inner+col]=fma(decay,s.y,delta*s.z);
#pragma clang loop unroll(full)
            for(int w=0;w<R4;++w) {
                const float4 k4=ks[t][i0/4+w];
                st[4*w]=fma(decay,st[4*w],k4.x*delta);st[4*w+1]=fma(decay,st[4*w+1],k4.y*delta);
                st[4*w+2]=fma(decay,st[4*w+2],k4.z*delta);st[4*w+3]=fma(decay,st[4*w+3],k4.w*delta);
            }
            if(a.p[9] && row<32 && ((a.snaps>>row)&1u)) {
                const ulong snap_at = ulong(popcount(a.snaps&((1u<<row)-1)))*a.stride+mine;
                if (a.snap_fmt == 0) {
                    device float* snap = a.p[9] + snap_at;
#pragma clang loop unroll(full)
                    for(int i=0;i<R;++i) snap[i]=st[i];
                } else if (a.snap_fmt == 1) {
                    device ushort* snap = reinterpret_cast<device ushort*>(a.p[9]) + snap_at;
                    bool ovf = false;
#pragma clang loop unroll(full)
                    for(int i=0;i<R;++i) snap[i] = rec_snap_pack_f16(st[i], ovf);
                    if (ovf) rec_snap_mark_ovf(a.p[10]);
                } else {
                    device ushort* snap = reinterpret_cast<device ushort*>(a.p[9]) + snap_at;
#pragma clang loop unroll(full)
                    for(int i=0;i<R;++i) snap[i] = rec_snap_pack_bf16(st[i]);
                }
            }
        }
    }
#pragma clang loop unroll(full)
    for(int i=0;i<R;++i) a.p[5][mine+i]=st[i];
}
template [[host_name("poly_gdn_scan_128")]] kernel decltype(poly_gdn_scan<128,4,16>) poly_gdn_scan<128,4,16>;
template [[host_name("poly_gdn_scan_128_tb8")]] kernel decltype(poly_gdn_scan<128,4,8>) poly_gdn_scan<128,4,8>;
template [[host_name("poly_gdn_scan_128_tb4")]] kernel decltype(poly_gdn_scan<128,4,4>) poly_gdn_scan<128,4,4>;
template [[host_name("poly_gdn_scan_64")]] kernel decltype(poly_gdn_scan<64,2,16>) poly_gdn_scan<64,2,16>;
kernel void poly_gdn_out(constant Args& a [[buffer(0)]],uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    ulong base=ulong(head)*a.dim;float ss=0;
    for(int i=lane;i<a.dim;i+=32) {float v=a.p[8][base+i];ss+=v*v;}
    float inv=rsqrt(warp_sum(ss)/a.dim+a.eps);
    for(int i=lane;i<a.dim;i+=32) {float z=a.p[6][base+i];a.p[8][base+i]*=inv*a.p[7][i]*(z/(1.0f+exp(-z)));}
}
kernel void poly_gdn_out_sigmoid(constant Args& a [[buffer(0)]],uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    ulong base=ulong(head)*a.dim;float ss=0;
    for(int i=lane;i<a.dim;i+=32) {float v=a.p[8][base+i];ss+=v*v;}
    float inv=rsqrt(warp_sum(ss)/a.dim+a.eps);
    for(int i=lane;i<a.dim;i+=32) {float z=a.p[6][base+i];a.p[8][base+i]*=inv*a.p[7][i]*(1.0f/(1.0f+exp(-z)));}
}

struct GdnGatesStridedArgs {
    device const float* ba_raw;
    device const float* dt;
    device const float* a;
    device float* alpha_out;
    device float* beta_out;
    int ba_stride, heads, rows, pad;
};
// Reads strided merged [beta | alpha] directly (beta FIRST [0..heads-1], alpha SECOND [heads..2*heads-1]),
// applying the exact softplus+exp decay and sigmoid gate transform into contiguous alpha_out / beta_out.
kernel void poly_gdn_gates_strided(constant GdnGatesStridedArgs& a [[buffer(0)]],
                                   uint i [[thread_position_in_grid]]) {
    const uint total = uint(a.rows) * uint(a.heads);
    if (i >= total) return;
    const uint row = i / uint(a.heads);
    const uint h = i - row * uint(a.heads);
    const ulong base = ulong(row) * ulong(a.ba_stride);
    const float b_raw = a.ba_raw[base + ulong(h)];
    const float a_raw = a.ba_raw[base + ulong(a.heads) + ulong(h)];
    const float g = a_raw + a.dt[h];
    a.alpha_out[i] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a.a[h]);
    a.beta_out[i] = 1.0f / (1.0f + exp(-b_raw));
}

struct GdnOutStridedArgs {
    device const float* z;
    device const float* norm;
    device float* out_f32;
    device half* out_f16;
    int z_stride, dim, heads, rows;
    float eps;
    int write_f32;
};
// Vectorized float4/half4 strided sigmoid-gated RMSNorm output (dim <= 256, dim % 4 == 0, z_stride % 4 == 0):
// loads out_f32 once into registers, emits FP16 directly to out_f16 (and skips FP32 writeback when write_f32 == 0).
kernel void poly_gdn_out_sigmoid_strided_vec4(constant GdnOutStridedArgs& a [[buffer(0)]],
                                              uint tg [[threadgroup_position_in_grid]],
                                              uint nt [[threads_per_threadgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    const uint head = tg * (nt >> 5) + sg;
    if (head >= uint(a.rows) * uint(a.heads)) return;
    const uint row = head / uint(a.heads);
    const uint h = head - row * uint(a.heads);
    const ulong base4 = (ulong(head) * ulong(a.dim)) >> 2;
    const ulong z_base4 = (ulong(row) * ulong(a.z_stride) + ulong(h) * ulong(a.dim)) >> 2;
    const int dim4 = a.dim >> 2;
    device float4* out4 = reinterpret_cast<device float4*>(a.out_f32) + base4;
    device const float4* z4 = reinterpret_cast<device const float4*>(a.z) + z_base4;
    device const float4* n4 = reinterpret_cast<device const float4*>(a.norm);
    device half4* out_h4 = a.out_f16 ? (reinterpret_cast<device half4*>(a.out_f16) + base4) : nullptr;

    float4 v_reg[2];
    float ss = 0.0f;
    int cnt = 0;
    for (int i4 = int(lane); i4 < dim4; i4 += 32) {
        const float4 v = out4[i4];
        v_reg[cnt++] = v;
        ss += dot(v, v);
    }
    const float inv = rsqrt(warp_sum(ss) / float(a.dim) + a.eps);
    cnt = 0;
    for (int i4 = int(lane); i4 < dim4; i4 += 32) {
        const float4 zv = z4[i4];
        const float4 val = v_reg[cnt++] * (inv * n4[i4] * (1.0f / (1.0f + exp(-zv))));
        if (out_h4) out_h4[i4] = half4(val);
        if (a.write_f32) out4[i4] = val;
    }
}
// Scalar fallback when z_stride % 4 != 0 or pointers are not 16B/8B aligned.
kernel void poly_gdn_out_sigmoid_strided(constant GdnOutStridedArgs& a [[buffer(0)]],
                                         uint tg [[threadgroup_position_in_grid]],
                                         uint nt [[threads_per_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const uint head = tg * (nt >> 5) + sg;
    if (head >= uint(a.rows) * uint(a.heads)) return;
    const uint row = head / uint(a.heads);
    const uint h = head - row * uint(a.heads);
    const ulong base = ulong(head) * ulong(a.dim);
    const ulong z_base = ulong(row) * ulong(a.z_stride) + ulong(h) * ulong(a.dim);
    float ss = 0.0f;
    for (int i = int(lane); i < a.dim; i += 32) {
        const float v = a.out_f32[base + ulong(i)];
        ss += v * v;
    }
    const float inv = rsqrt(warp_sum(ss) / float(a.dim) + a.eps);
    for (int i = int(lane); i < a.dim; i += 32) {
        const float zv = a.z[z_base + ulong(i)];
        const float val = a.out_f32[base + ulong(i)] * (inv * a.norm[i] * (1.0f / (1.0f + exp(-zv))));
        if (a.out_f16) a.out_f16[base + ulong(i)] = half(val);
        if (a.write_f32) a.out_f32[base + ulong(i)] = val;
    }
}
