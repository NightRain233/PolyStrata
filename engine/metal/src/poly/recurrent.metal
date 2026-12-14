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

// WY / UT chunked GDN recurrence (GC = 32, D = 128, FP32 simdgroup_float8x8 — works on all Apple Silicon M1..M5).
// Ported from strata engine's gdn_prompt.metal (gdn_cprep2 + gdn_cstate2) and adapted for strata-poly's layout:
//  - qkv is interleaved [rows][2*keys + heads][128], with q ALREADY scaled by 1/sqrt(128) in poly_gdn_norm.
//  - state is stored transposed as state[(h * 128 + j) * 128 + i] (j = value dim, i = key dim).
//  - Partial tail chunks (nb < 32) stage q/k through 1 KB per-TG qk_tmp / per-SG X slice to guarantee zero OOB reads.
struct GdnChunkArgs {
    device float* p[9];   // 0:qkv, 1:alpha, 2:beta, 3:state, 4:out, 5:U, 6:W, 7:lgo, 8:Mo
    int heads, keys, rows, pad;
};

kernel void poly_gdn_cprep(constant GdnChunkArgs& a [[buffer(0)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int S = 128;
    constexpr int GC = 32;
    threadgroup float4 Ks[GC * 32];       // 16,384 B: K[32][128]
    threadgroup float4 A4[GC * 8];        //  4,096 B: reused for M[32][32] then A[32][32]
    threadgroup float q_tmp[4][64];       //  1,024 B: guarded staging for partial tail Q
    threadgroup float lg[GC], bt[GC];     //    256 B
    threadgroup float* A = reinterpret_cast<threadgroup float*>(A4);
    threadgroup const float* Kf = reinterpret_cast<threadgroup const float*>(Ks);

    const int h = int(tg.x), c = int(tg.y);
    const int hv = a.heads, hkn = a.keys, hk = h % hkn, T = a.rows;
    const int NC = (T + GC - 1) / GC, t0 = c * GC, nb = min(GC, T - t0);
    const bool full_chunk = (nb == GC);
    const ulong keys_off = ulong(hkn) * ulong(S);
    const ulong row_n = ulong(2 * hkn + hv) * ulong(S);
    device const float* qkv = a.p[0];
    device const float* alpha = a.p[1];
    device const float* beta = a.p[2];

    if (tid == 0) {
        float s = 0.0f;
        for (int t = 0; t < GC; ++t) {
            if (t < nb) {
                const float dec = max(alpha[ulong(t0 + t) * ulong(hv) + ulong(h)], 1e-35f);
                // GDN ssm_a <= 0 keeps decay dec = exp(g) <= 1 (log(dec) <= 0); clamping guards log(0) underflow.
                s += clamp(log(dec), -80.0f, 0.0f);
            }
            lg[t] = s;
            bt[t] = t < nb ? beta[ulong(t0 + t) * ulong(hv) + ulong(h)] : 0.0f;
        }
    }
    for (int idx = int(tid); idx < GC * 32; idx += 128) {
        const int t = idx >> 5, w = idx & 31;
        if (t < nb) {
            device const float4* k4 = reinterpret_cast<device const float4*>(
                qkv + ulong(t0 + t) * row_n + keys_off + ulong(hk) * ulong(S));
            Ks[idx] = k4[w];
        } else {
            Ks[idx] = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: Lower-triangular M = Q * K^T via FP32 simdgroup_float8x8 (reads Q once per kb instead of 32x).
    {
        simdgroup_float8x8 acc[4];
#pragma clang loop unroll(full)
        for (int cb = 0; cb < 4; ++cb) acc[cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const float* qrow = qkv + ulong(t0 + 8 * int(sg)) * row_n + ulong(hk) * ulong(S);
        if (full_chunk) {
#pragma clang loop unroll(full)
            for (int kb = 0; kb < 16; ++kb) {
                simdgroup_float8x8 aq;
                simdgroup_load(aq, qrow + ulong(8 * kb), row_n);
                for (int cb = 0; cb <= int(sg); ++cb) {
                    simdgroup_float8x8 bk;
                    simdgroup_load(bk, Kf + ulong(8 * cb) * ulong(S) + ulong(8 * kb), S, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[cb], aq, bk, acc[cb]);
                }
            }
        } else {
            for (int kb = 0; kb < 16; ++kb) {
                const int r0 = int(lane) >> 3, c0 = int(lane) & 7;
                const int r1 = (int(lane) + 32) >> 3, c1 = (int(lane) + 32) & 7;
                const int tr0 = t0 + 8 * int(sg) + r0, tr1 = t0 + 8 * int(sg) + r1;
                q_tmp[sg][lane] = (tr0 < T) ? qkv[ulong(tr0) * row_n + ulong(hk) * ulong(S) + ulong(8 * kb + c0)] : 0.0f;
                q_tmp[sg][lane + 32] = (tr1 < T) ? qkv[ulong(tr1) * row_n + ulong(hk) * ulong(S) + ulong(8 * kb + c1)] : 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 aq;
                simdgroup_load(aq, q_tmp[sg], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int cb = 0; cb <= int(sg); ++cb) {
                    simdgroup_float8x8 bk;
                    simdgroup_load(bk, Kf + ulong(8 * cb) * ulong(S) + ulong(8 * kb), S, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[cb], aq, bk, acc[cb]);
                }
            }
        }
        for (int cb = 0; cb <= int(sg); ++cb) simdgroup_store(acc[cb], A + ulong(8 * int(sg)) * ulong(GC) + ulong(8 * cb), GC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* Mo = a.p[8];
    const ulong mo_base = (ulong(h) * ulong(NC) + ulong(c)) * ulong(GC * GC);
    for (int idx = int(tid); idx < GC * GC; idx += 128) {
        const int t = idx >> 5, s = idx & 31;
        Mo[mo_base + ulong(idx)] = (t < nb && s <= t) ? (A[idx] * exp(lg[t] - lg[s])) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Lower-triangular A = K * K^T from TGSM Ks via FP32 simdgroup_float8x8.
    {
        simdgroup_float8x8 acc[4];
#pragma clang loop unroll(full)
        for (int cb = 0; cb < 4; ++cb) acc[cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
        for (int kb = 0; kb < 16; ++kb) {
            simdgroup_float8x8 ak;
            simdgroup_load(ak, Kf + ulong(8 * int(sg)) * ulong(S) + ulong(8 * kb), S);
            for (int cb = 0; cb <= int(sg); ++cb) {
                simdgroup_float8x8 bk;
                simdgroup_load(bk, Kf + ulong(8 * cb) * ulong(S) + ulong(8 * kb), S, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[cb], ak, bk, acc[cb]);
            }
        }
        for (int cb = 0; cb <= int(sg); ++cb) simdgroup_store(acc[cb], A + ulong(8 * int(sg)) * ulong(GC) + ulong(8 * cb), GC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < GC * GC; idx += 128) {
        const int t = idx >> 5, s = idx & 31;
        A[idx] = (t < nb && s < t) ? (bt[t] * A[idx] * exp(lg[t] - lg[s])) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Forward substitution (I + A) U = beta * V, then (I + A) W = beta * exp(lg) * K (32 regs/thread).
    const int j = int(tid);
    const ulong uw_base = (ulong(h) * ulong(NC) + ulong(c)) * ulong(GC * S) + ulong(j);
    device float* uo = a.p[5] + uw_base;
    device float* wo = a.p[6] + uw_base;
    float x[GC];
#pragma clang loop unroll(full)
    for (int t = 0; t < GC; ++t) x[t] = 0.0f;
#pragma clang loop unroll(full)
    for (int t = 0; t < GC; ++t) {
        float b = (t < nb) ? (bt[t] * qkv[ulong(t0 + t) * row_n + 2ul * keys_off + ulong(h) * ulong(S) + ulong(j)]) : 0.0f;
#pragma clang loop unroll(full)
        for (int s4 = 0; s4 < (t + 3) / 4; ++s4) {
            const float4 ar = A4[t * 8 + s4];
            b = fma(-ar.x, x[4 * s4], b);
            b = fma(-ar.y, x[4 * s4 + 1], b);
            b = fma(-ar.z, x[4 * s4 + 2], b);
            b = fma(-ar.w, x[4 * s4 + 3], b);
        }
        x[t] = b;
        uo[ulong(t) * ulong(S)] = b;
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < GC; ++t) x[t] = 0.0f;
#pragma clang loop unroll(full)
    for (int t = 0; t < GC; ++t) {
        float b = (t < nb) ? (bt[t] * exp(lg[t]) * Kf[t * S + j]) : 0.0f;
#pragma clang loop unroll(full)
        for (int s4 = 0; s4 < (t + 3) / 4; ++s4) {
            const float4 ar = A4[t * 8 + s4];
            b = fma(-ar.x, x[4 * s4], b);
            b = fma(-ar.y, x[4 * s4 + 1], b);
            b = fma(-ar.z, x[4 * s4 + 2], b);
            b = fma(-ar.w, x[4 * s4 + 3], b);
        }
        x[t] = b;
        wo[ulong(t) * ulong(S)] = b;
    }
    if (tid < GC) a.p[7][(ulong(h) * ulong(NC) + ulong(c)) * ulong(GC) + ulong(tid)] = lg[tid];
}

// Templated WY/UT state scan over JT value columns per TG (JT=32 default: 4 TGs/head, 28,672 B TGSM, 2x less W/Q/K/M
// device load traffic, matching strata's gdn_cstate2; JT=16 optional A/B rollback: 8 TGs/head, 14,336 B TGSM).
// Branchless full-chunk hot loop + bounds-safe guarded partial tail chunk.
template <int JT>
kernel void poly_gdn_cstate_t(constant GdnChunkArgs& a [[buffer(0)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int S = 128;
    constexpr int GC = 32;
    constexpr int JB = JT / 8;        // 4 for JT=32, 2 for JT=16
    constexpr int NTG_H = S / JT;     // 4 for JT=32, 8 for JT=16
    // TGSM byte budget (JT=32): Sm (16,384) + Dl (4,096) + X (4,096) + Y (4,096) = 28,672 B (28 KB <= 32 KB Apple9/10 limit).
    threadgroup float Sm[S][JT];
    threadgroup float Dl[GC][JT];
    threadgroup float X[GC][JT];      // also reused as per-SG 64-float tail staging (&X[8 * sg][0])
    threadgroup float Y[GC][JT];

    const int h = int(tg.x) / NTG_H;
    const int j0 = (int(tg.x) % NTG_H) * JT;
    const int hv = a.heads, hkn = a.keys, hk = h % hkn, T = a.rows;
    const int NC = (T + GC - 1) / GC;
    const int n_full = T / GC;
    const ulong keys_off = ulong(hkn) * ulong(S);
    const ulong inner = ulong(hv) * ulong(S);
    const ulong row_n = 2ul * keys_off + inner;

    device const float* qkv = a.p[0];
    device float* state = a.p[3];
    device float* out = a.p[4];
    device const float* U = a.p[5];
    device const float* W = a.p[6];
    device const float* lgo = a.p[7];
    device const float* Mo = a.p[8];

    // Load transposed state[(h * 128 + j0 + j_loc) * 128 + i] coalesced along i into Sm[i][j_loc].
    for (int idx = int(tid); idx < JT * 32; idx += 128) {
        const int j_loc = idx >> 5, i4 = idx & 31;
        const float4 v = *reinterpret_cast<device const float4*>(
            state + ulong(h * S + j0 + j_loc) * ulong(S) + ulong(i4 * 4));
        Sm[i4 * 4 + 0][j_loc] = v.x;
        Sm[i4 * 4 + 1][j_loc] = v.y;
        Sm[i4 * 4 + 2][j_loc] = v.z;
        Sm[i4 * 4 + 3][j_loc] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 st[4][JB];
#pragma clang loop unroll(full)
    for (int rt = 0; rt < 4; ++rt) {
#pragma clang loop unroll(full)
        for (int jt = 0; jt < JB; ++jt) {
            simdgroup_load(st[rt][jt], &Sm[32 * sg + 8 * rt][8 * jt], JT);
        }
    }

    // Fast branchless loop over full 32-token chunks.
    for (int c = 0; c < n_full; ++c) {
        const int t0 = c * GC;
        device const float* Uc = U + (ulong(h) * ulong(NC) + ulong(c)) * ulong(GC * S);
        device const float* Wc = W + (ulong(h) * ulong(NC) + ulong(c)) * ulong(GC * S);
        device const float* Mc = Mo + (ulong(h) * ulong(NC) + ulong(c)) * ulong(GC * GC);
        device const float* lg = lgo + (ulong(h) * ulong(NC) + ulong(c)) * ulong(GC);
        if (c > 0) {
#pragma clang loop unroll(full)
            for (int rt = 0; rt < 4; ++rt) {
#pragma clang loop unroll(full)
                for (int jt = 0; jt < JB; ++jt) {
                    simdgroup_store(st[rt][jt], &Sm[32 * sg + 8 * rt][8 * jt], JT);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_float8x8 acc1[JB], acc2[JB];
#pragma clang loop unroll(full)
        for (int jt = 0; jt < JB; ++jt) {
            acc1[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc2[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        device const float* qrow = qkv + ulong(t0 + 8 * int(sg)) * row_n + ulong(hk) * ulong(S);
#pragma clang loop unroll(full)
        for (int kb = 0; kb < 16; ++kb) {
            simdgroup_float8x8 aw, aq;
            simdgroup_load(aw, Wc + ulong(8 * int(sg)) * ulong(S) + ulong(8 * kb), S);
            simdgroup_load(aq, qrow + ulong(8 * kb), row_n);
#pragma clang loop unroll(full)
            for (int jt = 0; jt < JB; ++jt) {
                simdgroup_float8x8 bs;
                simdgroup_load(bs, &Sm[8 * kb][8 * jt], JT);
                simdgroup_multiply_accumulate(acc1[jt], aw, bs, acc1[jt]);
                simdgroup_multiply_accumulate(acc2[jt], aq, bs, acc2[jt]);
            }
        }
#pragma clang loop unroll(full)
        for (int jt = 0; jt < JB; ++jt) {
            simdgroup_store(acc1[jt], &X[8 * sg][8 * jt], JT);
            simdgroup_store(acc2[jt], &Y[8 * sg][8 * jt], JT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < GC * JT; idx += 128) {
            const int t = idx / JT, j = idx & (JT - 1);
            Dl[t][j] = Uc[ulong(t) * ulong(S) + ulong(j0 + j)] - X[t][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int jt = 0; jt < JB; ++jt) acc1[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
        for (int kb = 0; kb < 4; ++kb) {
            simdgroup_float8x8 am;
            simdgroup_load(am, Mc + ulong(8 * int(sg)) * ulong(GC) + ulong(8 * kb), GC);
#pragma clang loop unroll(full)
            for (int jt = 0; jt < JB; ++jt) {
                simdgroup_float8x8 bd;
                simdgroup_load(bd, &Dl[8 * kb][8 * jt], JT);
                simdgroup_multiply_accumulate(acc1[jt], am, bd, acc1[jt]);
            }
        }
#pragma clang loop unroll(full)
        for (int jt = 0; jt < JB; ++jt) simdgroup_store(acc1[jt], &X[8 * sg][8 * jt], JT);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float lgl = lg[GC - 1], gl = exp(lgl);
        for (int idx = int(tid); idx < GC * JT; idx += 128) {
            const int t = idx / JT, j = idx & (JT - 1);
            out[ulong(t0 + t) * inner + ulong(h) * ulong(S) + ulong(j0 + j)] = fma(exp(lg[t]), Y[t][j], X[t][j]);
            Dl[t][j] *= exp(lgl - lg[t]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int rt = 0; rt < 4; ++rt) {
#pragma clang loop unroll(full)
            for (int jt = 0; jt < JB; ++jt) {
                st[rt][jt].thread_elements()[0] *= gl;
                st[rt][jt].thread_elements()[1] *= gl;
            }
        }
#pragma clang loop unroll(full)
        for (int kb = 0; kb < 4; ++kb) {
            simdgroup_float8x8 bd[JB];
#pragma clang loop unroll(full)
            for (int jt = 0; jt < JB; ++jt) simdgroup_load(bd[jt], &Dl[8 * kb][8 * jt], JT);
#pragma clang loop unroll(full)
            for (int rt = 0; rt < 4; ++rt) {
                simdgroup_float8x8 ak;
                device const float* kptr = qkv + ulong(t0 + 8 * kb) * row_n + keys_off +
                                           ulong(hk) * ulong(S) + ulong(32 * int(sg) + 8 * rt);
                simdgroup_load(ak, kptr, row_n, ulong2(0, 0), true);
#pragma clang loop unroll(full)
                for (int jt = 0; jt < JB; ++jt) simdgroup_multiply_accumulate(st[rt][jt], ak, bd[jt], st[rt][jt]);
            }
        }
    }

    // Optional single partial tail chunk (nb < 32), reusing each SG's slice of X (&X[8*sg][0]) as guarded 64-float staging.
    if (n_full * GC < T) {
        const int c = n_full;
        const int t0 = c * GC, nb = T - t0;
        device const float* Uc = U + (ulong(h) * ulong(NC) + ulong(c)) * ulong(GC * S);
        device const float* Wc = W + (ulong(h) * ulong(NC) + ulong(c)) * ulong(GC * S);
        device const float* Mc = Mo + (ulong(h) * ulong(NC) + ulong(c)) * ulong(GC * GC);
        device const float* lg = lgo + (ulong(h) * ulong(NC) + ulong(c)) * ulong(GC);
        if (c > 0) {
#pragma clang loop unroll(full)
            for (int rt = 0; rt < 4; ++rt) {
#pragma clang loop unroll(full)
                for (int jt = 0; jt < JB; ++jt) {
                    simdgroup_store(st[rt][jt], &Sm[32 * sg + 8 * rt][8 * jt], JT);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_float8x8 acc1[JB], acc2[JB];
#pragma clang loop unroll(full)
        for (int jt = 0; jt < JB; ++jt) {
            acc1[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc2[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        threadgroup float* qk_sg = &X[8 * sg][0];
        for (int kb = 0; kb < 16; ++kb) {
            simdgroup_float8x8 aw, aq;
            simdgroup_load(aw, Wc + ulong(8 * int(sg)) * ulong(S) + ulong(8 * kb), S);
            const int r0 = int(lane) >> 3, c0 = int(lane) & 7;
            const int r1 = (int(lane) + 32) >> 3, c1 = (int(lane) + 32) & 7;
            const int tr0 = t0 + 8 * int(sg) + r0, tr1 = t0 + 8 * int(sg) + r1;
            qk_sg[lane] = (tr0 < T) ? qkv[ulong(tr0) * row_n + ulong(hk) * ulong(S) + ulong(8 * kb + c0)] : 0.0f;
            qk_sg[lane + 32] = (tr1 < T) ? qkv[ulong(tr1) * row_n + ulong(hk) * ulong(S) + ulong(8 * kb + c1)] : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(aq, qk_sg, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int jt = 0; jt < JB; ++jt) {
                simdgroup_float8x8 bs;
                simdgroup_load(bs, &Sm[8 * kb][8 * jt], JT);
                simdgroup_multiply_accumulate(acc1[jt], aw, bs, acc1[jt]);
                simdgroup_multiply_accumulate(acc2[jt], aq, bs, acc2[jt]);
            }
        }
#pragma clang loop unroll(full)
        for (int jt = 0; jt < JB; ++jt) {
            simdgroup_store(acc1[jt], &X[8 * sg][8 * jt], JT);
            simdgroup_store(acc2[jt], &Y[8 * sg][8 * jt], JT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < GC * JT; idx += 128) {
            const int t = idx / JT, j = idx & (JT - 1);
            Dl[t][j] = t < nb ? (Uc[ulong(t) * ulong(S) + ulong(j0 + j)] - X[t][j]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int jt = 0; jt < JB; ++jt) acc1[jt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int kb = 0; kb < 4; ++kb) {
            simdgroup_float8x8 am;
            simdgroup_load(am, Mc + ulong(8 * int(sg)) * ulong(GC) + ulong(8 * kb), GC);
#pragma clang loop unroll(full)
            for (int jt = 0; jt < JB; ++jt) {
                simdgroup_float8x8 bd;
                simdgroup_load(bd, &Dl[8 * kb][8 * jt], JT);
                simdgroup_multiply_accumulate(acc1[jt], am, bd, acc1[jt]);
            }
        }
#pragma clang loop unroll(full)
        for (int jt = 0; jt < JB; ++jt) simdgroup_store(acc1[jt], &X[8 * sg][8 * jt], JT);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float lgl = lg[nb - 1], gl = exp(lgl);
        for (int idx = int(tid); idx < GC * JT; idx += 128) {
            const int t = idx / JT, j = idx & (JT - 1);
            if (t < nb) {
                out[ulong(t0 + t) * inner + ulong(h) * ulong(S) + ulong(j0 + j)] = fma(exp(lg[t]), Y[t][j], X[t][j]);
                Dl[t][j] *= exp(lgl - lg[t]);
            } else {
                Dl[t][j] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int rt = 0; rt < 4; ++rt) {
#pragma clang loop unroll(full)
            for (int jt = 0; jt < JB; ++jt) {
                st[rt][jt].thread_elements()[0] *= gl;
                st[rt][jt].thread_elements()[1] *= gl;
            }
        }
        for (int kb = 0; kb < 4; ++kb) {
            simdgroup_float8x8 bd[JB];
#pragma clang loop unroll(full)
            for (int jt = 0; jt < JB; ++jt) simdgroup_load(bd[jt], &Dl[8 * kb][8 * jt], JT);
            for (int rt = 0; rt < 4; ++rt) {
                const int ri0 = int(lane) >> 3, cs0 = int(lane) & 7;
                const int ri1 = (int(lane) + 32) >> 3, cs1 = (int(lane) + 32) & 7;
                const int tk0 = t0 + 8 * kb + cs0, tk1 = t0 + 8 * kb + cs1;
                qk_sg[lane] = (tk0 < T)
                    ? qkv[ulong(tk0) * row_n + keys_off + ulong(hk) * ulong(S) + ulong(32 * int(sg) + 8 * rt + ri0)]
                    : 0.0f;
                qk_sg[lane + 32] = (tk1 < T)
                    ? qkv[ulong(tk1) * row_n + keys_off + ulong(hk) * ulong(S) + ulong(32 * int(sg) + 8 * rt + ri1)]
                    : 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 ak;
                simdgroup_load(ak, qk_sg, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                for (int jt = 0; jt < JB; ++jt) simdgroup_multiply_accumulate(st[rt][jt], ak, bd[jt], st[rt][jt]);
            }
        }
    }

    // Store final state transposed back into state[(h * 128 + j0 + j_loc) * 128 + i] coalesced along i.
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int rt = 0; rt < 4; ++rt) {
#pragma clang loop unroll(full)
        for (int jt = 0; jt < JB; ++jt) {
            simdgroup_store(st[rt][jt], &Sm[32 * sg + 8 * rt][8 * jt], JT);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < JT * 32; idx += 128) {
        const int j_loc = idx >> 5, i4 = idx & 31;
        const float4 v(Sm[i4 * 4 + 0][j_loc], Sm[i4 * 4 + 1][j_loc], Sm[i4 * 4 + 2][j_loc], Sm[i4 * 4 + 3][j_loc]);
        *reinterpret_cast<device float4*>(state + ulong(h * S + j0 + j_loc) * ulong(S) + ulong(i4 * 4)) = v;
    }
}
template [[host_name("poly_gdn_cstate_32")]] kernel decltype(poly_gdn_cstate_t<32>) poly_gdn_cstate_t<32>;
template [[host_name("poly_gdn_cstate_16")]] kernel decltype(poly_gdn_cstate_t<16>) poly_gdn_cstate_t<16>;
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
