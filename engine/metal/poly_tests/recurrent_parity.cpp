#include "test_utils.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include <cstdint>
#include <cstring>
#include <limits>
namespace p=strata::poly;
namespace {
int compare_f32_exact(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &ref[i], 4);
        if (a != b) ++bad;
    }
    std::printf("%s: %d bit mismatches out of %zu\n", label, bad, ref.size());
    return bad;
}
int compare_u16_exact(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, const char* label) {
    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) ++bad;
    }
    std::printf("%s: %d bit mismatches out of %zu\n", label, bad, ref.size());
    return bad;
}
int check_slice_untouched(const std::vector<float>& got, const std::vector<float>& orig,
                          int rows, int stride, int col_begin, int col_end, const char* label) {
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        const size_t base = size_t(r) * size_t(stride);
        for (int c = col_begin; c < col_end; ++c) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &got[base + size_t(c)], 4);
            std::memcpy(&b, &orig[base + size_t(c)], 4);
            if (a != b) ++bad;
        }
    }
    std::printf("%s: %d modified elements\n", label, bad);
    return bad;
}
}
int main(){
    int bad=0;g::Stream stream;ck(g::stream_create(&stream));
    // 5 rows: a SIMD group to each state column; 40: a lane to each (poly_gdn_scan, heads of 64 and 128), q and k
    // staged in blocks the 40 rows cross
    for(int rows:{5,40})for(int dim:{32,64,128,256}){
        const int heads=4,keys=2;const size_t row_n=(2*keys+heads)*dim,state_n=heads*dim*dim,stride=state_n+17;const unsigned snaps=0x15;
        auto qkv=values(rows*row_n,.7f),alpha=values(rows*heads,.4f),beta=values(rows*heads,.2f),dt=values(heads,.1f),decay=values(heads,.1f),state=values(state_n,.03f),z=values(rows*heads*dim,.8f),norm=values(dim,.1f);
        for(auto& v:decay)v=-.4f-std::abs(v);for(auto& v:norm)v+=1;
        Buffer dq(qkv),da(alpha),db(beta),dd(dt),ddec(decay),dstate(state),dz(z),dn(norm),out(rows*heads*dim*4),snap(stride*3*4);
        std::vector<float> ref(rows*heads*dim),snapref(stride*3,0);
        int saved=0;
        for(int r=0;r<rows;++r){
            float* x=qkv.data()+r*row_n;
            for(int h=0;h<keys;++h){double qs=0,ks=0;for(int i=0;i<dim;++i){qs+=double(x[h*dim+i])*x[h*dim+i];ks+=double(x[(keys+h)*dim+i])*x[(keys+h)*dim+i];}
                for(int i=0;i<dim;++i){x[h*dim+i]/=std::sqrt(qs+1e-5)*std::sqrt(double(dim));x[(keys+h)*dim+i]/=std::sqrt(ks+1e-5);}}
            for(int h=0;h<heads;++h){double g=alpha[r*heads+h]+dt[h];alpha[r*heads+h]=std::exp(std::log1p(std::exp(g))*decay[h]);beta[r*heads+h]=1/(1+std::exp(-beta[r*heads+h]));
                for(int j=0;j<dim;++j){float* col=state.data()+(h*dim+j)*dim;double sk=0;for(int i=0;i<dim;++i)sk+=double(col[i])*alpha[r*heads+h]*x[(keys+h%keys)*dim+i];
                    double d=(x[(2*keys+h)*dim+j]-sk)*beta[r*heads+h],o=0;
                    for(int i=0;i<dim;++i){col[i]=col[i]*alpha[r*heads+h]+x[(keys+h%keys)*dim+i]*d;o+=double(col[i])*x[(h%keys)*dim+i];}ref[(r*heads+h)*dim+j]=o;}
                double ss=0;for(int j=0;j<dim;++j){double v=ref[(r*heads+h)*dim+j];ss+=v*v;}
                for(int j=0;j<dim;++j){size_t at=(r*heads+h)*dim+j;ref[at]*=norm[j]/std::sqrt(ss/dim+1e-5)*(z[at]/(1+std::exp(-z[at])));}
            }
            if(r<32 && ((snaps>>r)&1u)){std::copy(state.begin(),state.end(),snapref.begin()+saved*stride);++saved;}
        }
        ck(g::memset_async(snap.ptr,0,stride*3*4,stream));
        p::gdn_step(dq.as(),da.as(),db.as(),dd.as(),ddec.as(),dstate.as(),dz.as(),dn.as(),out.as(),dim,heads,keys,rows,1e-5f,stream,snap.as(),stride,snaps);ck(g::stream_synchronize(stream));
        bad+=compare(out.read(ref.size()),ref,"GDN output",2e-4f);bad+=compare(dstate.read(state.size()),state,"GDN state");bad+=compare(snap.read(snapref.size()),snapref,"GDN snapshots");
        bad+=compare(dq.read(qkv.size()),qkv,"GDN normalized Q/K");bad+=compare(da.read(alpha.size()),alpha,"GDN decay");
    }
    // The fourth convolution tap and sparse snapshots, used by Qwen's GDN.
    int channels=37,rows=7;auto x=values(channels*rows),w=values(channels*4,.3f),state=values(channels*3,.1f);auto ref=values(x.size(),0),snapref=values(channels*3*3,0);
    Buffer dx(x),dw(w),ds(state),out(x.size()*4),snap(snapref.size()*4);unsigned mask=0x49;int saved=0;
    for(int r=0;r<rows;++r){for(int c=0;c<channels;++c){float* st=state.data()+c*3;float v=st[0]*w[c*4]+st[1]*w[c*4+1]+st[2]*w[c*4+2]+x[r*channels+c]*w[c*4+3];ref[r*channels+c]=v/(1+std::exp(-v));st[0]=st[1];st[1]=st[2];st[2]=x[r*channels+c];}if((mask>>r)&1){std::copy(state.begin(),state.end(),snapref.begin()+saved*state.size());++saved;}}
    p::conv4_silu(dx.as(),ds.as(),dw.as(),out.as(),channels,rows,stream,snap.as(),state.size(),mask);ck(g::stream_synchronize(stream));bad+=compare(out.read(ref.size()),ref,"conv4 output");bad+=compare(snap.read(snapref.size()),snapref,"conv4 snapshots");
    bad+=compare(ds.read(state.size()),state,"conv4 state");
    // LFM2's short convolution (B * x in, C * out, two taps of state), over two calls: 7 rows, then 1 (fewer rows
    // than the state holds, so part of the old state stays)
    {
        int ch=29;auto xs=values(ch*3*8,.7f),ws=values(ch*3,.4f),st=values(ch*2,.2f);auto stref=st;std::vector<float> want(ch*8);
        for(int r=0;r<8;++r)for(int c=0;c<ch;++c){const float* x=&xs[r*ch*3];float v=x[c]*x[2*ch+c];float* s=&stref[c*2];
            want[r*ch+c]=(s[0]*ws[c*3]+s[1]*ws[c*3+1]+v*ws[c*3+2])*x[ch+c];s[0]=s[1];s[1]=v;}
        Buffer dxs(xs),dws(ws),dst(st),o(ch*8*4);
        p::shortconv(dxs.as(),dst.as(),dws.as(),o.as(),ch,7,stream,nullptr,0,0);
        p::shortconv(dxs.as()+ch*3*7,dst.as(),dws.as(),o.as()+ch*7,ch,1,stream,nullptr,0,0);ck(g::stream_synchronize(stream));
        bad+=compare(o.read(want.size()),want,"short conv output");bad+=compare(dst.read(stref.size()),stref,"short conv state");
    }
    // Strided conv4_silu on interleaved [qkv | z] matches q4_split_2d + conv4_silu bit-for-bit, leaving z untouched.
    for (int srows : {7, 128}) {
        const int dim = 128, heads = 4, keys = 2;
        const int conv_dim = (2 * keys + heads) * dim;
        const int d_inner = heads * dim;
        const int x_stride = conv_dim + d_inner;
        const size_t state_n = size_t(conv_dim) * 3;
        const size_t snap_stride = state_n + 13;
        const unsigned smask = (srows == 7) ? 0x49u : 0x105u;
        const int n_snaps = 3;
        auto qg = values(size_t(srows) * size_t(x_stride), 0.7f);
        auto cw = values(size_t(conv_dim) * 4, 0.3f);
        auto st0 = values(state_n, 0.1f);
        Buffer dqg_ref(qg), dqg_str(qg), dcw(cw);
        Buffer dproj(size_t(srows) * size_t(conv_dim) * 4), dz(size_t(srows) * size_t(d_inner) * 4);
        Buffer dst_ref(st0), dst_str(st0);
        Buffer dout_ref(size_t(srows) * size_t(conv_dim) * 4), dout_str(size_t(srows) * size_t(conv_dim) * 4);
        Buffer dsnap_ref(snap_stride * size_t(n_snaps) * 4), dsnap_str(snap_stride * size_t(n_snaps) * 4);
        ck(g::memset_async(dsnap_ref.ptr, 0, snap_stride * size_t(n_snaps) * 4, stream));
        ck(g::memset_async(dsnap_str.ptr, 0, snap_stride * size_t(n_snaps) * 4, stream));
        p::q4_split_2d(dqg_ref.as(), dproj.as(), dz.as(), conv_dim, d_inner, srows, stream);
        p::conv4_silu(dproj.as(), dst_ref.as(), dcw.as(), dout_ref.as(), conv_dim, srows, stream,
                      dsnap_ref.as(), snap_stride, smask);
        p::conv4_silu_strided(dqg_str.as(), x_stride, dst_str.as(), dcw.as(), dout_str.as(), conv_dim, srows, stream,
                              dsnap_str.as(), snap_stride, smask);
        ck(g::stream_synchronize(stream));
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d out", srows);
        bad += compare_f32_exact(dout_str.read(size_t(srows) * size_t(conv_dim)),
                                 dout_ref.read(size_t(srows) * size_t(conv_dim)), lbl);
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d state", srows);
        bad += compare_f32_exact(dst_str.read(state_n), dst_ref.read(state_n), lbl);
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d snaps", srows);
        bad += compare_f32_exact(dsnap_str.read(snap_stride * size_t(n_snaps)),
                                 dsnap_ref.read(snap_stride * size_t(n_snaps)), lbl);
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d z untouched", srows);
        bad += check_slice_untouched(dqg_str.read(qg.size()), qg, srows, x_stride, conv_dim, x_stride, lbl);
    }
    // Strided gdn_step_sigmoid on interleaved [qkv | z] and [beta | alpha], FP32 and direct FP16 output.
    {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(true);
        const int dim = 128, heads = 4, keys = 2;
        const int conv_dim = (2 * keys + heads) * dim;
        const int d_inner = heads * dim;
        const int z_stride = conv_dim + d_inner;
        const int ab_stride = 2 * heads;
        const size_t state_n = size_t(heads) * size_t(dim) * size_t(dim);
        for (int grows : {5, 40, 128, 256}) {
            const size_t qkv_n = size_t(grows) * size_t(conv_dim);
            const size_t out_n = size_t(grows) * size_t(d_inner);
            auto qkv = values(qkv_n, 0.7f);
            auto qg = values(size_t(grows) * size_t(z_stride), 0.8f);
            auto ba = values(size_t(grows) * size_t(ab_stride), 0.35f);
            auto dt = values(heads, 0.1f);
            auto dec = values(heads, 0.1f);
            for (auto& v : dec) v = -0.4f - std::abs(v);
            auto st0 = values(state_n, 0.03f);
            auto norm = values(dim, 0.1f);
            for (auto& v : norm) v += 1.0f;

            Buffer ddt(dt), ddec(dec), dnorm(norm);
            // Reference: q4_split_2d + packed gdn_step_sigmoid + to_half
            Buffer dqkv_r(qkv), dqg_r(qg), dba_r(ba), dst_r(st0);
            Buffer dproj_r(qkv_n * 4), dz_r(out_n * 4);
            Buffer dbeta_r(size_t(grows) * size_t(heads) * 4), dalpha_r(size_t(grows) * size_t(heads) * 4);
            Buffer dout_r(out_n * 4), douth_r(out_n * 2);
            p::q4_split_2d(dqg_r.as(), dproj_r.as(), dz_r.as(), conv_dim, d_inner, grows, stream);
            p::q4_split_2d(dba_r.as(), dbeta_r.as(), dalpha_r.as(), heads, heads, grows, stream);
            p::gdn_step_sigmoid(dqkv_r.as(), dalpha_r.as(), dbeta_r.as(), ddt.as(), ddec.as(), dst_r.as(),
                                dz_r.as(), dnorm.as(), dout_r.as(), dim, heads, keys, grows, 1e-5f, stream);
            p::to_half(dout_r.as(), douth_r.ptr, d_inner, d_inner, grows, stream);

            // Strided FP32 (out_h = nullptr)
            Buffer dqkv_s1(qkv), dqg_s1(qg), dba_s1(ba), dst_s1(st0), dout_s1(out_n * 4);
            p::gdn_step_sigmoid_strided(dqkv_s1.as(), dba_s1.as() + heads, dba_s1.as(), ab_stride,
                                        ddt.as(), ddec.as(), dst_s1.as(), dqg_s1.as() + conv_dim, z_stride,
                                        dnorm.as(), dout_s1.as(), nullptr, dim, heads, keys, grows, 1e-5f, stream);

            // Strided direct FP16 (out_h != nullptr)
            Buffer dqkv_s2(qkv), dqg_s2(qg), dba_s2(ba), dst_s2(st0), dout_s2(out_n * 4), douth_s2(out_n * 2);
            p::gdn_step_sigmoid_strided(dqkv_s2.as(), dba_s2.as() + heads, dba_s2.as(), ab_stride,
                                        ddt.as(), ddec.as(), dst_s2.as(), dqg_s2.as() + conv_dim, z_stride,
                                        dnorm.as(), dout_s2.as(), douth_s2.ptr, dim, heads, keys, grows, 1e-5f, stream);
            ck(g::stream_synchronize(stream));

            const auto ref_out = dout_r.read(out_n);
            const auto ref_st = dst_r.read(state_n);
            const auto ref_h = douth_r.read<uint16_t>(out_n);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f32 out", grows);
            bad += compare_f32_exact(dout_s1.read(out_n), ref_out, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f32 state", grows);
            bad += compare_f32_exact(dst_s1.read(state_n), ref_st, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f32 qkv half untouched", grows);
            bad += check_slice_untouched(dqg_s1.read(qg.size()), qg, grows, z_stride, 0, conv_dim, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f16 out", grows);
            bad += compare_u16_exact(douth_s2.read<uint16_t>(out_n), ref_h, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f16 state", grows);
            bad += compare_f32_exact(dst_s2.read(state_n), ref_st, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f16 qkv half untouched", grows);
            bad += check_slice_untouched(dqg_s2.read(qg.size()), qg, grows, z_stride, 0, conv_dim, lbl);
        }
        g::metal::set_optimize(prev_opt);
    }
    // Direct FP16 swiglu_clamp_half matches swiglu_clamp + to_half bit-for-bit (unclamped and clamped).
    {
        const int srows = 64, n_ff = 256;
        const int total = srows * n_ff;
        auto gv = values(size_t(total), 12.0f);
        auto uv = values(size_t(total), 12.0f);
        for (size_t i = 0; i < uv.size(); ++i) uv[i] = 12.0f * std::cos(float(i) * 0.29f - 0.11f);
        Buffer dg(gv), du(uv), df32(size_t(total) * 4), dh_ref(size_t(total) * 2), dh_got(size_t(total) * 2);
        for (float limit : {std::numeric_limits<float>::infinity(), 7.0f}) {
            p::swiglu_clamp(dg.as(), du.as(), df32.as(), total, limit, stream);
            p::to_half(df32.as(), dh_ref.ptr, n_ff, n_ff, srows, stream);
            const bool ok = p::swiglu_clamp_half(dg.as(), du.as(), dh_got.ptr, total, limit, stream);
            ck(g::stream_synchronize(stream));
            if (!ok) {
                std::printf("swiglu_clamp_half(limit=%g) returned false\n", limit);
                ++bad;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "swiglu_clamp_half limit=%g", limit);
            bad += compare_u16_exact(dh_got.read<uint16_t>(size_t(total)), dh_ref.read<uint16_t>(size_t(total)), lbl);
        }
    }
    ck(g::stream_destroy(stream));return bad?1:0;
}
