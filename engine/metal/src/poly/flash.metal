// attend_batch(): a prompt batch's attention on the matrix units (Metal 4's matmul2d for D=64/128 and D=256
// fallback; 16 KB TGSM simdgroup_matrix poly_flash_256_mma for D=256 with per<=8).  Loads K and V directly from fp16
// or q8_0 caches (with ring wrapping) into a reused threadgroup tile.  Zero kv16 copy.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Args {   // attention.metal's
    device void* p[11]; long pos;
    int dim,heads,kv,rows,window,ring,whole,stride,rot,sections,kind;
    float scale,eps;
};
constant constexpr int QB=16,KC=32;

template<int D,bool IS_Q8>
inline void load_kv_tile(device const void* raw,device const void* codes,device const void* scales,
                         threadgroup half* kv,long c0,int nc,int nkv,int kh,int ring,uint tid,int nth) {
    constexpr int D4=D/4;
    for(int it=int(tid);it<KC*D4;it+=nth) {
        const int c=it/D4,d=(it%D4)*4;
        threadgroup half4* dst=reinterpret_cast<threadgroup half4*>(kv+it*4);
        if(c>=nc) { *dst=half4(0.0h); continue; }
        const long pos_k=c0+long(c);
        const long cell=ring>0?pos_k%ring:pos_k;
        const ulong at=(ulong(cell)*nkv+kh)*D+d;
        if(IS_Q8) {
            const float sc=float(static_cast<device const half*>(scales)[at>>5]);
            const char4 q4=*reinterpret_cast<device const char4*>(static_cast<device const char*>(codes)+at);
            *dst=half4(float4(q4)*sc);
        } else {
            *dst=*reinterpret_cast<device const half4*>(static_cast<device const half*>(raw)+at);
        }
    }
}

template<int D,int G,bool IS_Q8>
kernel void poly_flash_g(constant Args& a [[buffer(0)]],uint2 tg [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NTH=G*32;
    constexpr int RAW_BYTES=(KC*D*2)>(G*QB*KC*4)?(KC*D*2):(G*QB*KC*4);
    threadgroup half qs[G*QB*D];
    threadgroup uint32_t raw[RAW_BYTES/4];
    threadgroup half p[G*QB*KC];
    threadgroup float fac[G*QB],lsum[G*QB],mrun[G*QB];
    threadgroup half* kv=reinterpret_cast<threadgroup half*>(raw);
    threadgroup float* sp=reinterpret_cast<threadgroup float*>(raw);

    const int per=a.heads/a.kv,n_gqa=(per+G-1)/G;
    const int kh=int(tg.x)/n_gqa,gt=int(tg.x)%n_gqa,hp0=gt*G,nh_tile=min(G,per-hp0);
    const int t0=int(tg.y)*QB,n=min(QB,a.rows-t0);
    const bool active_sg=int(sg)<nh_tile;
    const int h_sg=kh*per+hp0+int(sg);
    const long start=a.pos,last=a.whole?start+a.rows-1:start+t0+n-1;
    const long first=a.window>0?max(0L,start+t0-a.window+1):0;

    device const float* q=static_cast<device const float*>(a.p[0]);
    for(int i=int(tid);i<G*QB*D;i+=NTH) {
        const int g_loc=i/(QB*D),rem=i%(QB*D),r=rem/D,d=rem%D;
        qs[i]=(g_loc<nh_tile && r<n)?half(q[(ulong(t0+r)*a.heads+(kh*per+hp0+g_loc))*D+d]):half(0.0h);
    }
    for(int i=int(tid);i<G*QB;i+=NTH) { mrun[i]=-INFINITY;lsum[i]=0.0f;fac[i]=0.0f; }

    constexpr auto dS=matmul2d_descriptor(QB,KC,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO=matmul2d_descriptor(QB,64,32,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS,execution_simdgroup> opS;
    matmul2d<dO,execution_simdgroup> opO;

    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tQ_sg(qs+int(sg)*QB*D,dextents<int32_t,2>(D,QB));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tP_sg(p+int(sg)*QB*KC,dextents<int32_t,2>(KC,QB));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tKV(kv,dextents<int32_t,2>(D,KC));

    auto tPh=tP_sg.template slice<32,QB>(0,0);
    auto rv0=tKV.template slice<64,32>(0,0);
    using PType=__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>;
    using VType=__tensor_ops_detail::__remove_addrspace_t<decltype(rv0)>;
    auto acc=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot0=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot1=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot2=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot3=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    for(uint16_t i=0;i<tot0.get_capacity();++i) if(tot0.is_valid_element(i)) tot0[i]=0.0f;
    if(D>=128) for(uint16_t i=0;i<tot1.get_capacity();++i) if(tot1.is_valid_element(i)) tot1[i]=0.0f;
    if(D>=256) {
        for(uint16_t i=0;i<tot2.get_capacity();++i) if(tot2.is_valid_element(i)) tot2[i]=0.0f;
        for(uint16_t i=0;i<tot3.get_capacity();++i) if(tot3.is_valid_element(i)) tot3[i]=0.0f;
    }

    auto tA0=tQ_sg.template slice<32,QB>(0,0);
    auto tB0=tKV.template slice<32,KC>(0,0);
    using AType=__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>;
    using KType=__tensor_ops_detail::__remove_addrspace_t<decltype(tB0)>;
    auto s=opS.template get_destination_cooperative_tensor<AType,KType,float>();

    constexpr int TPR=32/QB,KPT=KC/TPR;
    const int r=int(lane)/TPR,j=int(lane)%TPR,k1=j*KPT;
    const long own=start+t0+r,lo=a.window>0?max(0L,own-a.window+1):0,hi=a.whole?start+a.rows-1:own;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for(long c0=first;c0<=last;c0+=KC) {
        const int nc=int(min(long(KC),last-c0+1));
        load_kv_tile<D,IS_Q8>(a.p[1],a.p[5],a.p[6],kv,c0,nc,a.kv,kh,a.ring,tid,NTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if(active_sg) {
            for(uint16_t i=0;i<s.get_capacity();++i) if(s.is_valid_element(i)) s[i]=0.0f;
            for(int k0=0;k0<D;k0+=32) {
                auto tA=tQ_sg.template slice<32,QB>(k0,0);
                auto tB=tKV.template slice<32,KC>(k0,0);
                opS.run(tA,tB,s);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if(active_sg) {
            tensor<threadgroup float,dextents<int32_t,2>,tensor_inline> tS(sp+int(sg)*QB*KC,dextents<int32_t,2>(KC,QB));
            s.store(tS);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int sg_off=int(sg)*QB,sp_base=int(sg)*QB*KC+r*KC;
            int c1=0,c2=0;
            float m0=0.0f,m=0.0f;
            if(r<n) {
                c1=int(clamp(lo-c0,0L,long(nc)));c2=int(clamp(hi-c0+1,0L,long(nc)));
                m0=mrun[sg_off+r];m=m0;
                float vreg[KPT];
                for(int c=max(c1,k1);c<min(c2,k1+KPT);++c) {
                    const float v=sp[sp_base+c]*a.scale;
                    vreg[c-k1]=v;
                    m=max(m,v);
                }
                m=max(m,simd_shuffle_xor(m,1));
                for(int c=k1;c<k1+KPT;++c) {
                    const float e=c>=c1 && c<c2?exp(vreg[c-k1]-m):0.0f;
                    sp[sp_base+c]=e;
                    p[sp_base+c]=half(e);
                }
            } else {
                for(int c=k1;c<k1+KPT;++c) p[sp_base+c]=half(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if(j==0) {
                if(r<n) {
                    const float f=m==-INFINITY?1.0f:exp(m0-m);
                    float l=lsum[sg_off+r]*f;
                    for(int c=c1;c<c2;++c) l+=sp[sp_base+c];
                    mrun[sg_off+r]=m;lsum[sg_off+r]=l;fac[sg_off+r]=f;
                } else fac[sg_off+r]=0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_kv_tile<D,IS_Q8>(a.p[2],a.p[7],a.p[8],kv,c0,nc,a.kv,kh,a.ring,tid,NTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if(active_sg) {
            const int sg_off=int(sg)*QB;
            for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
            auto rv_0=tKV.template slice<64,32>(0,0);
            opO.run(tPh,rv_0,acc);
            for(uint16_t i=0;i<acc.get_capacity();++i)
                if(acc.is_valid_element(i)) tot0[i]=fma(tot0[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
            if(D>=128) {
                for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
                auto rv_1=tKV.template slice<64,32>(64,0);
                opO.run(tPh,rv_1,acc);
                for(uint16_t i=0;i<acc.get_capacity();++i)
                    if(acc.is_valid_element(i)) tot1[i]=fma(tot1[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
            }
            if(D>=256) {
                for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
                auto rv_2=tKV.template slice<64,32>(128,0);
                opO.run(tPh,rv_2,acc);
                for(uint16_t i=0;i<acc.get_capacity();++i)
                    if(acc.is_valid_element(i)) tot2[i]=fma(tot2[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
                for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
                auto rv_3=tKV.template slice<64,32>(192,0);
                opO.run(tPh,rv_3,acc);
                for(uint16_t i=0;i<acc.get_capacity();++i)
                    if(acc.is_valid_element(i)) tot3[i]=fma(tot3[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if(!active_sg) return;
    device float* out=static_cast<device float*>(a.p[3]);
    const int sg_off=int(sg)*QB;
    for(uint16_t i=0;i<tot0.get_capacity();++i)
        if(tot0.is_valid_element(i)) {
            const auto ix=tot0.get_multidimensional_index(i);
            const int rr=ix[1];
            if(rr<n) {
                const float ls=lsum[sg_off+rr];
                out[(ulong(t0+rr)*a.heads+h_sg)*D+ix[0]]=ls>0.0f?tot0[i]/ls:0.0f;
            }
        }
    if(D>=128) for(uint16_t i=0;i<tot1.get_capacity();++i)
        if(tot1.is_valid_element(i)) {
            const auto ix=tot1.get_multidimensional_index(i);
            const int rr=ix[1];
            if(rr<n) {
                const float ls=lsum[sg_off+rr];
                out[(ulong(t0+rr)*a.heads+h_sg)*D+64+ix[0]]=ls>0.0f?tot1[i]/ls:0.0f;
            }
        }
    if(D>=256) {
        for(uint16_t i=0;i<tot2.get_capacity();++i)
            if(tot2.is_valid_element(i)) {
                const auto ix=tot2.get_multidimensional_index(i);
                const int rr=ix[1];
                if(rr<n) {
                    const float ls=lsum[sg_off+rr];
                    out[(ulong(t0+rr)*a.heads+h_sg)*D+128+ix[0]]=ls>0.0f?tot2[i]/ls:0.0f;
                }
            }
        for(uint16_t i=0;i<tot3.get_capacity();++i)
            if(tot3.is_valid_element(i)) {
                const auto ix=tot3.get_multidimensional_index(i);
                const int rr=ix[1];
                if(rr<n) {
                    const float ls=lsum[sg_off+rr];
                    out[(ulong(t0+rr)*a.heads+h_sg)*D+192+ix[0]]=ls>0.0f?tot3[i]/ls:0.0f;
                }
            }
    }
    if(a.p[10] && int(lane)<n) {
        const int rr=int(lane);
        const float ls=lsum[sg_off+rr];
        device float* ml=static_cast<device float*>(a.p[10])+2*(ulong(t0+rr)*a.heads+ulong(h_sg));
        ml[0]=ls>0.0f?mrun[sg_off+rr]:-INFINITY;
        ml[1]=ls;
    }
}

#define PFLASH(D,G,Q8) template [[host_name("poly_flash_g_" #D "_" #G "_" #Q8)]] kernel decltype(poly_flash_g<D,G,bool(Q8)>) poly_flash_g<D,G,bool(Q8)>;
#define PFLASH_D(D,G) PFLASH(D,G,0) PFLASH(D,G,1)
PFLASH_D(64,1) PFLASH_D(64,2) PFLASH_D(64,3) PFLASH_D(64,4)
PFLASH_D(128,1) PFLASH_D(128,2) PFLASH_D(128,3) PFLASH_D(128,4)
PFLASH_D(256,1)

struct FlashRow256Q8 {
    uint2 raw;
    half sc;
};

inline long flash_key_cell(long c0, int rel, int n_here, int ring) {
    if (rel >= n_here) return -1L;
    const long pos_k = c0 + long(rel);
    return ring > 0 ? pos_k % long(ring) : pos_k;
}

inline FlashRow256Q8 flash_prefetch_row256_q8(device const char* q8_codes,
                                              device const half* q8_scales,
                                              ulong cs, ulong ss,
                                              long cell, int kvh, uint lane) {
    if (cell < 0L) return {uint2(0u), half(0.0h)};
    const ulong row = ulong(cell);
    const ulong col_off = ulong(kvh * 256) + ulong(lane * 8u);
    return {
        *reinterpret_cast<device const uint2*>(q8_codes + row * cs + col_off),
        q8_scales[row * ss + ulong(kvh * 8) + ulong(lane >> 2u)]
    };
}

inline uint4 flash_prefetch_row256_f16(device const half* f16_ptr,
                                       ulong f16_rs,
                                       long cell, int kvh, uint lane) {
    if (cell < 0L) return uint4(0u);
    const ulong col_off = ulong(kvh * 256) + ulong(lane * 8u);
    return *reinterpret_cast<device const uint4*>(f16_ptr + ulong(cell) * f16_rs + col_off);
}

inline void flash_store_row256_q8(FlashRow256Q8 b, threadgroup half* dst_row, uint lane) {
    const float sc = float(b.sc);
    *reinterpret_cast<threadgroup half4*>(dst_row + lane * 8u) = half4(float4(as_type<char4>(b.raw.x)) * sc);
    *reinterpret_cast<threadgroup half4*>(dst_row + lane * 8u + 4u) = half4(float4(as_type<char4>(b.raw.y)) * sc);
}

inline void flash_store_row256_f16(uint4 raw, threadgroup half* dst_row, uint lane) {
    *reinterpret_cast<threadgroup uint4*>(dst_row + lane * 8u) = raw;
}

// High-throughput simdgroup_matrix dense batch attention for dim == 256, 1 <= per <= 8.
// 128 threads = 4 warps; qt = 8 / per tokens packed per TG; grid = (kv, (rows + qt - 1) / qt, 1).
// Total TG memory = 15,968 B (<= 16 KB -> 2 concurrent TGs/core, +8 half bank-conflict-free strides).
template <bool IS_Q8>
kernel void poly_flash_256_mma(constant Args& a [[buffer(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    constexpr int kQStride = 264;   // 256 + 8 half -> 4 banks mod 32
    constexpr int kKvStride = 264;  // 256 + 8 half -> 4 banks mod 32 (16-byte aligned rows)
    constexpr int kPfStride = 64;   // 64 float
    constexpr int kPhStride = 72;   // 64 + 8 half -> 4 banks mod 32

    threadgroup half sq_h[8][kQStride];                  // 4,224 B
    threadgroup uint4 skv_raw[(16 * kKvStride) / 8];     // 8,448 B -> skv[16][264] + o_tmp
    threadgroup float sp_f[8][kPfStride];                // 2,048 B
    threadgroup uint4 sp_h_raw[(8 * kPhStride) / 8];     // 1,152 B -> sp_h[8][72] + sp_tmp[2][64]
    threadgroup float s_m[8];                            //    32 B
    threadgroup float s_l[8];                            //    32 B
    threadgroup float s_alpha[8];                        //    32 B

    threadgroup half* skv = reinterpret_cast<threadgroup half*>(skv_raw);
    threadgroup half* sp_h = reinterpret_cast<threadgroup half*>(sp_h_raw);
    threadgroup float* sp_tmp = reinterpret_cast<threadgroup float*>(sp_h_raw);

    const int per = a.heads / a.kv;
    const int qt = 8 / per;
    const int kvh = int(tg.x);
    const int t0 = int(tg.y) * qt;
    const int n_tok = min(qt, a.rows - t0);
    const int active_rows = n_tok * per;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const float* q = static_cast<device const float*>(a.p[0]);
    for (int m = 0; m < 8; ++m) {
        if (m < active_rows) {
            const int dt = m / per;
            const int h_loc = m % per;
            device const float* q_row = q + (ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc)) * 256ul;
            sq_h[m][tid] = half(q_row[tid]);
            sq_h[m][tid + 128u] = half(q_row[tid + 128u]);
        } else {
            sq_h[m][tid] = half(0.0h);
            sq_h[m][tid + 128u] = half(0.0h);
        }
    }
    if (tid < 8u) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* k_f16 = static_cast<device const half*>(a.p[1]);
    device const half* v_f16 = static_cast<device const half*>(a.p[2]);
    device const char* k_codes = static_cast<device const char*>(a.p[5]);
    device const half* k_scales = static_cast<device const half*>(a.p[6]);
    device const char* v_codes = static_cast<device const char*>(a.p[7]);
    device const half* v_scales = static_cast<device const half*>(a.p[8]);
    const ulong f16_rs = ulong(a.kv) * 256ul;
    const ulong q8_cs = ulong(a.kv) * 256ul;
    const ulong q8_ss = ulong(a.kv) * 8ul;

    // Warp-private 528-float slice inside skv (2,112 B): holds all 8 O_acc tiles (512 floats) at once.
    threadgroup float* o_tmp = reinterpret_cast<threadgroup float*>(skv + warp * 4u * uint(kKvStride));
    const uint kh = warp >> 1u;
    const uint dh = warp & 1u;

    simdgroup_float8x8 O_acc[8];
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        O_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const long first_tg = a.window > 0 ? max(0L, a.pos + long(t0) - long(a.window) + 1L) : 0L;
    const long last_tg = a.whole ? (a.pos + long(a.rows) - 1L) : (a.pos + long(t0 + n_tok) - 1L);

    for (long c0 = first_tg; c0 <= last_tg; c0 += 64L) {
        const int n_here = int(min(64L, last_tg - c0 + 1L));

        // Phase 1: Q (8x256) * K_chunk^T (256x64) -> sp_f (8x64), software-pipelined 16 K rows/step.
        {
            FlashRow256Q8 kq_buf[4];
            uint4 kf_buf[4];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const long cell = flash_key_cell(c0, int(warp * 4u + r), n_here, a.ring);
                if (IS_Q8) kq_buf[r] = flash_prefetch_row256_q8(k_codes, k_scales, q8_cs, q8_ss, cell, kvh, lane);
                else       kf_buf[r] = flash_prefetch_row256_f16(k_f16, f16_rs, cell, kvh, lane);
            }

            for (int c_tile = 0; c_tile < n_here; c_tile += 16) {
#pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    threadgroup half* dst = skv + (warp * 4u + r) * uint(kKvStride);
                    if (IS_Q8) flash_store_row256_q8(kq_buf[r], dst, lane);
                    else       flash_store_row256_f16(kf_buf[r], dst, lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (c_tile + 16 < n_here) {
#pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const long cell = flash_key_cell(c0, c_tile + 16 + int(warp * 4u + r), n_here, a.ring);
                        if (IS_Q8) kq_buf[r] = flash_prefetch_row256_q8(k_codes, k_scales, q8_cs, q8_ss, cell, kvh, lane);
                        else       kf_buf[r] = flash_prefetch_row256_f16(k_f16, f16_rs, cell, kvh, lane);
                    }
                }

                if (c_tile + int(kh) * 8 < n_here) {
                    simdgroup_float8x8 S_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    const int d_base = int(dh) * 128;
                    threadgroup half* sk_half = skv + kh * 8u * uint(kKvStride) + d_base;
#pragma clang loop unroll(full)
                    for (int d = 0; d < 128; d += 8) {
                        simdgroup_half8x8 mq, mk;
                        simdgroup_load(mq, &sq_h[0][d_base + d], kQStride, ulong2(0, 0), false);
                        simdgroup_load(mk, sk_half + d, kKvStride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(S_acc, mq, mk, S_acc);
                    }
                    if (dh == 0u) {
                        simdgroup_store(S_acc, &sp_f[0][c_tile + int(kh) * 8], kPfStride, ulong2(0, 0), false);
                    } else {
                        simdgroup_store(S_acc, sp_tmp + kh * 64u, 8, ulong2(0, 0), false);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint mh = tid >> 4u;
                const uint mc = tid & 15u;
                if (c_tile + int(mc) < n_here) {
                    sp_f[mh][c_tile + int(mc)] += sp_tmp[(mc >> 3u) * 64u + mh * 8u + (mc & 7u)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase 2: FP32 online softmax. Each of 4 warps handles 2 packed query rows.
        for (int hh = 0; hh < 2; ++hh) {
            const int m = int(warp) + hh * 4;
            if (m < active_rows) {
                const int dt = m / per;
                const long own = a.pos + long(t0 + dt);
                const long lo_m = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
                const long hi_m = a.whole ? (a.pos + long(a.rows) - 1L) : own;
                const long k0_pos = c0 + long(lane);
                const long k1_pos = k0_pos + 32L;
                const bool valid0 = (int(lane) < n_here) && (k0_pos >= lo_m) && (k0_pos <= hi_m);
                const bool valid1 = (int(lane) + 32 < n_here) && (k1_pos >= lo_m) && (k1_pos <= hi_m);
                const float s0 = valid0 ? (sp_f[m][lane] * a.scale) : -INFINITY;
                const float s1 = valid1 ? (sp_f[m][lane + 32u] * a.scale) : -INFINITY;
                const float m_chunk = simd_max(max(s0, s1));
                float alpha = 1.0f;
                float w0 = 0.0f;
                float w1 = 0.0f;
                if (m_chunk != -INFINITY) {
                    const float m_old = s_m[m];
                    const float m_new = max(m_old, m_chunk);
                    alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                    w0 = valid0 ? exp(s0 - m_new) : 0.0f;
                    w1 = valid1 ? exp(s1 - m_new) : 0.0f;
                    const float l_chunk = simd_sum(w0 + w1);
                    if (lane == 0u) {
                        s_m[m] = m_new;
                        s_l[m] = fma(s_l[m], alpha, l_chunk);
                    }
                }
                sp_h[m * kPhStride + int(lane)] = half(w0);
                sp_h[m * kPhStride + int(lane) + 32] = half(w1);
                if (lane == 0u) s_alpha[m] = alpha;
            } else {
                sp_h[m * kPhStride + int(lane)] = half(0.0h);
                sp_h[m * kPhStride + int(lane) + 32] = half(0.0h);
                if (lane == 0u) s_alpha[m] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: P (8x64) * V_chunk (64x256) -> O_acc[0..7] (8x64 per warp).
        if (c0 > first_tg) {
            bool need_rescale = false;
            for (int m = 0; m < active_rows; ++m) {
                if (s_alpha[m] != 1.0f) need_rescale = true;
            }
            if (need_rescale) {
                const uint r0 = lane >> 3u;
                const uint r1 = (lane + 32u) >> 3u;
                const float a0 = s_alpha[r0];
                const float a1 = s_alpha[r1];
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_store(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    o_tmp[j * 64u + lane] *= a0;
                    o_tmp[j * 64u + lane + 32u] *= a1;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_load(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Software-pipelined 16 full V rows/step overlapping device prefetch with 16 back-to-back MMAs.
        {
            FlashRow256Q8 vq_buf[4];
            uint4 vf_buf[4];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const long cell = flash_key_cell(c0, int(warp * 4u + r), n_here, a.ring);
                if (IS_Q8) vq_buf[r] = flash_prefetch_row256_q8(v_codes, v_scales, q8_cs, q8_ss, cell, kvh, lane);
                else       vf_buf[r] = flash_prefetch_row256_f16(v_f16, f16_rs, cell, kvh, lane);
            }

            const uint d_warp = warp * 64u;
            for (int k0 = 0; k0 < n_here; k0 += 16) {
#pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    threadgroup half* dst = skv + (warp * 4u + r) * uint(kKvStride);
                    if (IS_Q8) flash_store_row256_q8(vq_buf[r], dst, lane);
                    else       flash_store_row256_f16(vf_buf[r], dst, lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (k0 + 16 < n_here) {
#pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const long cell = flash_key_cell(c0, k0 + 16 + int(warp * 4u + r), n_here, a.ring);
                        if (IS_Q8) vq_buf[r] = flash_prefetch_row256_q8(v_codes, v_scales, q8_cs, q8_ss, cell, kvh, lane);
                        else       vf_buf[r] = flash_prefetch_row256_f16(v_f16, f16_rs, cell, kvh, lane);
                    }
                }

                simdgroup_half8x8 mp0;
                simdgroup_load(mp0, sp_h + k0, kPhStride, ulong2(0, 0), false);
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, skv + d_warp + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O_acc[j], mp0, mv, O_acc[j]);
                }
                if (k0 + 8 < n_here) {
                    simdgroup_half8x8 mp1;
                    simdgroup_load(mp1, sp_h + k0 + 8, kPhStride, ulong2(0, 0), false);
                    threadgroup half* sv1 = skv + 8u * uint(kKvStride) + d_warp;
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, sv1 + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(O_acc[j], mp1, mv, O_acc[j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Phase 4: Final output normalization O_acc[0..7] / s_l -> out (all 8 tiles at once).
    const uint r0 = lane >> 3u;
    const uint c0_l = lane & 7u;
    const uint r1 = (lane + 32u) >> 3u;
    const float l0 = (int(r0) < active_rows) ? s_l[r0] : 0.0f;
    const float l1 = (int(r1) < active_rows) ? s_l[r1] : 0.0f;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        simdgroup_store(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device float* out = static_cast<device float*>(a.p[3]);
    const uint d_base = warp * 64u + c0_l;
    if (int(r0) < active_rows) {
        const int dt0 = int(r0) / per;
        const int h0 = int(r0) % per;
        device float* o_row0 = out + (ulong(t0 + dt0) * ulong(a.heads) + ulong(kvh * per + h0)) * 256ul;
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            o_row0[ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane] * inv_l0;
        }
    }
    if (int(r1) < active_rows) {
        const int dt1 = int(r1) / per;
        const int h1 = int(r1) % per;
        device float* o_row1 = out + (ulong(t0 + dt1) * ulong(a.heads) + ulong(kvh * per + h1)) * 256ul;
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            o_row1[ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane + 32u] * inv_l1;
        }
    }
    if (a.p[10] && int(tid) < active_rows) {
        const int m = int(tid);
        const int dt = m / per;
        const int h_loc = m % per;
        const float ls = s_l[m];
        device float* ml = static_cast<device float*>(a.p[10]) +
                           2ul * (ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc));
        ml[0] = ls > 0.0f ? s_m[m] : -INFINITY;
        ml[1] = ls;
    }
}

template [[host_name("poly_flash_256_mma_0")]] kernel decltype(poly_flash_256_mma<false>) poly_flash_256_mma<false>;
template [[host_name("poly_flash_256_mma_1")]] kernel decltype(poly_flash_256_mma<true>) poly_flash_256_mma<true>;

// Apple10 Metal 4 MPP COOP_K4 dense batch attention for dim == 256, 1 <= per <= 16.
// 128 threads = 4 simdgroups; packs QB = 16 query rows (qt = 16 / per tokens/TG -> 2x KV reuse on per=8);
// grid = (kv, (rows + qt - 1) / qt, 1).
// Phase 1 (S = Q K^T): direct COOP_K4 char4/half4 loads into right-input cooperative tensor `rk`, 0 K-loop barriers.
// Phase 2: all-4-SG FP32 online softmax. Phase 3 (O = fac * O + P * V): coalesced V into reused 16 KB TGSM, FP32 acc.
template <bool IS_Q8>
kernel void poly_flash_256_mpp(constant Args& a [[buffer(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int KC_MPP = 64;
    threadgroup half sq[16 * 256];              //  8,192 B
    threadgroup uint32_t raw[16384 / 4];        // 16,384 B: sp[4][16*64] fp32 OR sv[32*256] fp16
    threadgroup half p[16 * KC_MPP];            //  2,048 B
    threadgroup float mrun[16], lsum[16], fac[16]; // 192 B

    threadgroup float* sp = reinterpret_cast<threadgroup float*>(raw);
    threadgroup half* sv = reinterpret_cast<threadgroup half*>(raw);

    const int per = a.heads / a.kv;
    const int qt = 16 / per;
    const int kvh = int(tg.x);
    const int t0 = int(tg.y) * qt;
    const int n_tok = min(qt, a.rows - t0);
    const int active_rows = n_tok * per;
    const int d0 = int(sg) * 64;

    device const float* q = static_cast<device const float*>(a.p[0]);
    for (int m = 0; m < 16; ++m) {
        if (m < active_rows) {
            const int dt = m / per;
            const int h_loc = m % per;
            device const float* q_row = q + (ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc)) * 256ul;
            sq[m * 256 + int(tid)] = half(q_row[tid]);
            sq[m * 256 + int(tid) + 128] = half(q_row[tid + 128u]);
        } else {
            sq[m * 256 + int(tid)] = half(0.0h);
            sq[m * 256 + int(tid) + 128] = half(0.0h);
        }
    }
    if (tid < 16u) {
        mrun[tid] = -INFINITY;
        lsum[tid] = 0.0f;
        fac[tid] = 1.0f;
    }

    device const half* k_f16 = static_cast<device const half*>(a.p[1]);
    device const half* v_f16 = static_cast<device const half*>(a.p[2]);
    device const char* k_codes = static_cast<device const char*>(a.p[5]);
    device const half* k_scales = static_cast<device const half*>(a.p[6]);
    device const char* v_codes = static_cast<device const char*>(a.p[7]);
    device const half* v_scales = static_cast<device const half*>(a.p[8]);
    const ulong f16_rs = ulong(a.kv) * 256ul;
    const ulong q8_cs = ulong(a.kv) * 256ul;
    const ulong q8_ss = ulong(a.kv) * 8ul;

    constexpr auto dS = matmul2d_descriptor(16, KC_MPP, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sq, dextents<int32_t, 2>(256, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(KC_MPP, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(sv, dextents<int32_t, 2>(256, 32));

    auto tPh0 = tP.template slice<32, 16>(0, 0);
    auto tV0 = tV.template slice<64, 32>(0, 0);
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tPh0)>;
    using VType = __tensor_ops_detail::__remove_addrspace_t<decltype(tV0)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    auto acc = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) tot[i] = 0.0f;

    auto rk = opS.template get_right_input_cooperative_tensor<half, half, float>();
    auto tQ0 = tQ.template slice<32, 16>(0, 0);
    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ0)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>;
    auto s = opS.template get_destination_cooperative_tensor<QType, KType, float>();

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const long first_tg = a.window > 0 ? max(0L, a.pos + long(t0) - long(a.window) + 1L) : 0L;
    const long last_tg = a.whole ? (a.pos + long(a.rows) - 1L) : (a.pos + long(t0 + n_tok) - 1L);

    for (long c0 = first_tg; c0 <= last_tg; c0 += long(KC_MPP)) {
        const int n_here = int(min(long(KC_MPP), last_tg - c0 + 1L));

        // Phase 1: S[16 x 64] partial over this SG's 64 dims via COOP_K4 direct K load.
        for (uint16_t i = 0; i < s.get_capacity(); ++i)
            if (s.is_valid_element(i)) s[i] = 0.0f;
        for (int k0 = d0; k0 < d0 + 64; k0 += 32) {
            const uint16_t cap = rk.get_capacity();
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; i += 4) {
                const auto ix = rk.get_multidimensional_index(i);
                const int k = k0 + ix[0], c = ix[1];
                const long cell = flash_key_cell(c0, c, n_here, a.ring);
                half4 w = half4(0.0h);
                if (cell >= 0L) {
                    if (IS_Q8) {
                        const ulong off = ulong(cell) * q8_cs + ulong(kvh) * 256ul + ulong(k);
                        const char4 q4 = *reinterpret_cast<device const char4*>(k_codes + off);
                        const float sc = float(k_scales[ulong(cell) * q8_ss + ulong(kvh) * 8ul + ulong(k >> 5)]);
                        w = half4(float4(q4) * sc);
                    } else {
                        const ulong off = ulong(cell) * f16_rs + ulong(kvh) * 256ul + ulong(k);
                        w = *reinterpret_cast<device const half4*>(k_f16 + off);
                    }
                }
                rk[i] = w.x; rk[i + 1] = w.y; rk[i + 2] = w.z; rk[i + 3] = w.w;
            }
            auto tA = tQ.template slice<32, 16>(k0, 0);
            opS.run(tA, rk, s);
        }
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp + int(sg) * 16 * KC_MPP, dextents<int32_t, 2>(KC_MPP, 16));
        s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: All-4-SG FP32 online softmax with causal/window/whole mask.
        threadgroup const float* sp0 = sp;
        threadgroup const float* sp1 = sp + 16 * KC_MPP;
        threadgroup const float* sp2 = sp + 32 * KC_MPP;
        threadgroup const float* sp3 = sp + 48 * KC_MPP;
        for (int hh = 0; hh < 4; ++hh) {
            const int m = int(sg) + hh * 4;
            if (m < active_rows) {
                const int dt = m / per;
                const long own = a.pos + long(t0 + dt);
                const long lo_m = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
                const long hi_m = a.whole ? (a.pos + long(a.rows) - 1L) : own;
                const long k0_pos = c0 + long(lane);
                const long k1_pos = k0_pos + 32L;
                const bool v0 = (int(lane) < n_here) && (k0_pos >= lo_m) && (k0_pos <= hi_m);
                const bool v1 = (int(lane) + 32 < n_here) && (k1_pos >= lo_m) && (k1_pos <= hi_m);
                const int q0 = m * KC_MPP + int(lane);
                const int q1 = q0 + 32;
                const float s0 = v0 ? (((sp0[q0] + sp1[q0]) + (sp2[q0] + sp3[q0])) * a.scale) : -INFINITY;
                const float s1 = v1 ? (((sp0[q1] + sp1[q1]) + (sp2[q1] + sp3[q1])) * a.scale) : -INFINITY;
                const float m_chunk = simd_max(max(s0, s1));
                float alpha = 1.0f, w0 = 0.0f, w1 = 0.0f;
                if (m_chunk != -INFINITY) {
                    const float m_old = mrun[m];
                    const float m_new = max(m_old, m_chunk);
                    alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                    w0 = v0 ? exp(s0 - m_new) : 0.0f;
                    w1 = v1 ? exp(s1 - m_new) : 0.0f;
                    const float l_chunk = simd_sum(w0 + w1);
                    if (lane == 0u) {
                        mrun[m] = m_new;
                        lsum[m] = fma(lsum[m], alpha, l_chunk);
                    }
                }
                p[q0] = half(w0);
                p[q1] = half(w1);
                if (lane == 0u) fac[m] = alpha;
            } else {
                p[m * KC_MPP + int(lane)] = half(0.0h);
                p[m * KC_MPP + int(lane) + 32] = half(0.0h);
                if (lane == 0u) fac[m] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: O = fac * O + P * V in FP32, reusing `raw` as coalesced sv[32][256].
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int sub = 0; sub < KC_MPP; sub += 32) {
            if (sub >= n_here) break;
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                const int c_loc = int(sg) * 8 + r;
                const long cell = flash_key_cell(c0, sub + c_loc, n_here, a.ring);
                threadgroup half* dst = sv + c_loc * 256 + int(lane) * 8;
                if (cell >= 0L) {
                    const ulong col = ulong(kvh) * 256ul + ulong(lane) * 8ul;
                    if (IS_Q8) {
                        const uint2 q8 = *reinterpret_cast<device const uint2*>(v_codes + ulong(cell) * q8_cs + col);
                        const float sc = float(v_scales[ulong(cell) * q8_ss + ulong(kvh) * 8ul + ulong(lane >> 2u)]);
                        *reinterpret_cast<threadgroup half4*>(dst) = half4(float4(as_type<char4>(q8.x)) * sc);
                        *reinterpret_cast<threadgroup half4*>(dst + 4) = half4(float4(as_type<char4>(q8.y)) * sc);
                    } else {
                        *reinterpret_cast<threadgroup uint4*>(dst) =
                            *reinterpret_cast<device const uint4*>(v_f16 + ulong(cell) * f16_rs + col);
                    }
                } else {
                    *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tPh = tP.template slice<32, 16>(sub, 0);
            auto tVsg = tV.template slice<64, 32>(d0, 0);
            opO.run(tPh, tVsg, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i))
                tot[i] = fma(tot[i], fac[acc.get_multidimensional_index(i)[1]], acc[i]);
    }

    // Phase 4: FP32 normalize, store output and optional ml_out.
    device float* out = static_cast<device float*>(a.p[3]);
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int m = ix[1], d = d0 + ix[0];
            if (m < active_rows) {
                const int dt = m / per;
                const int h_loc = m % per;
                const float ls = lsum[m];
                out[(ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc)) * 256ul + ulong(d)] =
                    ls > 0.0f ? (tot[i] / ls) : 0.0f;
            }
        }
    }
    if (a.p[10] && int(tid) < active_rows) {
        const int m = int(tid);
        const int dt = m / per;
        const int h_loc = m % per;
        const float ls = lsum[m];
        device float* ml = static_cast<device float*>(a.p[10]) +
                           2ul * (ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc));
        ml[0] = ls > 0.0f ? mrun[m] : -INFINITY;
        ml[1] = ls;
    }
}

template [[host_name("poly_flash_256_mpp_0")]] kernel decltype(poly_flash_256_mpp<false>) poly_flash_256_mpp<false>;
template [[host_name("poly_flash_256_mpp_1")]] kernel decltype(poly_flash_256_mpp<true>) poly_flash_256_mpp<true>;
