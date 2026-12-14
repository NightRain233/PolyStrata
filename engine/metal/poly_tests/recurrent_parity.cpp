#include "test_utils.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "../../src/poly/qwen4_kernels.hpp"
#include <algorithm>
#include <cstring>
namespace p=strata::poly;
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
    // WY/UT chunked GDN (dim=128, snap=nullptr, snaps=0): exercises full chunks, partial tail chunks (40, 57, 300),
    // super_rows boundaries (600 > 512 on <= 32 GB machines; 1040, 1100 > 1024 on > 32 GB machines), SiLU + sigmoid
    // output gates, and near-zero decay stability.  Runs under STRATA_METAL_GDN_CHUNK=1 on Apple9 & Apple10
    // (poly_recurrent_parity_chunk, poly_recurrent_parity_chunk_jt16); otherwise checks poly_gdn_scan.
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    for (int rows : {32, 40, 57, 64, 128, 300, 600, 1040, 1100}) {
        for (bool use_sigmoid : {false, true}) {
            const int dim = 128, heads = 4, keys = 2;
            const size_t row_n = size_t(2 * keys + heads) * dim, state_n = size_t(heads) * dim * dim;
            auto qkv = values(rows * row_n, .5f);
            auto alpha = values(rows * heads, .4f);
            auto beta = values(rows * heads, .2f);
            auto dt = values(heads, .1f);
            auto decay = values(heads, .1f);
            auto state = values(state_n, .02f);
            auto z = values(rows * heads * dim, .6f);
            auto norm = values(dim, .1f);
            for (auto& v : decay) v = -.4f - std::abs(v);
            for (auto& v : norm) v += 1.0f;
            // Inject extreme negative decay (near-zero exp) on a few tokens to verify log clamp stability.
            if (rows == 57) {
                for (int h = 0; h < heads; ++h) alpha[17 * heads + h] = 120.0f;
            }
            Buffer dq(qkv), da(alpha), db(beta), dd(dt), ddec(decay), dstate(state), dz(z), dn(norm), out(rows * heads * dim * 4);
            std::vector<float> ref(rows * heads * dim);
            for (int r = 0; r < rows; ++r) {
                float* x = qkv.data() + size_t(r) * row_n;
                for (int h = 0; h < keys; ++h) {
                    double qs = 0, ks = 0;
                    for (int i = 0; i < dim; ++i) {
                        qs += double(x[h * dim + i]) * x[h * dim + i];
                        ks += double(x[(keys + h) * dim + i]) * x[(keys + h) * dim + i];
                    }
                    for (int i = 0; i < dim; ++i) {
                        x[h * dim + i] /= std::sqrt(qs + 1e-5) * std::sqrt(double(dim));
                        x[(keys + h) * dim + i] /= std::sqrt(ks + 1e-5);
                    }
                }
                for (int h = 0; h < heads; ++h) {
                    double g = alpha[r * heads + h] + dt[h];
                    double sp = g > 20.0 ? g : std::log1p(std::exp(g));
                    alpha[r * heads + h] = float(std::exp(sp * decay[h]));
                    beta[r * heads + h] = float(1.0 / (1.0 + std::exp(-double(beta[r * heads + h]))));
                    for (int j = 0; j < dim; ++j) {
                        float* col = state.data() + (h * dim + j) * dim;
                        double sk = 0;
                        for (int i = 0; i < dim; ++i) sk += double(col[i]) * alpha[r * heads + h] * x[(keys + h % keys) * dim + i];
                        double d = (x[(2 * keys + h) * dim + j] - sk) * beta[r * heads + h], o = 0;
                        for (int i = 0; i < dim; ++i) {
                            col[i] = float(double(col[i]) * alpha[r * heads + h] + double(x[(keys + h % keys) * dim + i]) * d);
                            o += double(col[i]) * x[(h % keys) * dim + i];
                        }
                        ref[(r * heads + h) * dim + j] = float(o);
                    }
                    double ss = 0;
                    for (int j = 0; j < dim; ++j) { double v = ref[(r * heads + h) * dim + j]; ss += v * v; }
                    for (int j = 0; j < dim; ++j) {
                        size_t at = (r * heads + h) * dim + j;
                        double gv = use_sigmoid ? (1.0 / (1.0 + std::exp(-double(z[at]))))
                                                : (double(z[at]) / (1.0 + std::exp(-double(z[at]))));
                        ref[at] = float(double(ref[at]) * norm[j] / std::sqrt(ss / dim + 1e-5) * gv);
                    }
                }
            }
            if (use_sigmoid) {
                p::gdn_step_sigmoid(dq.as(), da.as(), db.as(), dd.as(), ddec.as(), dstate.as(), dz.as(), dn.as(),
                                    out.as(), dim, heads, keys, rows, 1e-5f, stream);
            } else {
                p::gdn_step(dq.as(), da.as(), db.as(), dd.as(), ddec.as(), dstate.as(), dz.as(), dn.as(),
                            out.as(), dim, heads, keys, rows, 1e-5f, stream);
            }
            ck(g::stream_synchronize(stream));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "GDN chunk rows=%d %s out", rows, use_sigmoid ? "sig" : "silu");
            bad += compare(out.read(ref.size()), ref, lbl, 5e-4f);
            std::snprintf(lbl, sizeof(lbl), "GDN chunk rows=%d %s state", rows, use_sigmoid ? "sig" : "silu");
            bad += compare(dstate.read(state.size()), state, lbl, 5e-4f);
        }
    }
    g::metal::set_optimize(prev_opt);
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

    // ---- Wave2-B: q4_conv4_silu_strided vs conv4_silu (contiguous & strided, vec4 & scalar, multi-call carry) ----
    {
        const int row_cases[] = {1, 2, 3, 4, 15, 16, 17, 33, 64, 1024};
        for (int ch : {256, 8192}) {
            for (int extra_stride : {0, 4096}) {
                const int x_stride = ch + extra_stride;
                auto w = values(size_t(ch) * 4, 0.35f);
                auto st0 = values(size_t(ch) * 3, 0.2f);
                Buffer dw(w);
                for (int r : row_cases) {
                    // Build strided input [r, x_stride] and contiguous slice [r, ch].
                    auto x_strided = values(size_t(r) * size_t(x_stride), 0.7f);
                    std::vector<float> x_contig(size_t(r) * size_t(ch));
                    for (int t = 0; t < r; ++t) {
                        std::memcpy(x_contig.data() + size_t(t) * size_t(ch),
                                    x_strided.data() + size_t(t) * size_t(x_stride),
                                    size_t(ch) * sizeof(float));
                    }
                    Buffer dx_s(x_strided), dx_c(x_contig), ds_ref(st0), ds_got(st0);
                    Buffer do_ref(size_t(r) * size_t(ch) * 4), do_got(size_t(r) * size_t(ch) * 4);
                    p::conv4_silu(dx_c.as(), ds_ref.as(), dw.as(), do_ref.as(), ch, r, stream);
                    p::q4_conv4_silu_strided(dx_s.as(), x_stride, ds_got.as(), dw.as(), do_got.as(), ch, r, stream);
                    ck(g::stream_synchronize(stream));
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "conv4_strided ch=%d str=%d r=%d out", ch, x_stride, r);
                    bad += compare(do_got.read(size_t(r) * size_t(ch)), do_ref.read(size_t(r) * size_t(ch)), lbl, 1e-5f);
                    std::snprintf(lbl, sizeof(lbl), "conv4_strided ch=%d str=%d r=%d state", ch, x_stride, r);
                    bad += compare(ds_got.read(st0.size()), ds_ref.read(st0.size()), lbl, 1e-5f);
                }
            }
        }
        // Scalar fallback (non-multiple-of-4 channels and stride)
        {
            const int ch = 37, x_stride = 53;
            auto w = values(size_t(ch) * 4, 0.35f);
            auto st0 = values(size_t(ch) * 3, 0.2f);
            Buffer dw(w);
            for (int r : {1, 2, 3, 16, 17, 65}) {
                auto x_strided = values(size_t(r) * size_t(x_stride), 0.7f);
                std::vector<float> x_contig(size_t(r) * size_t(ch));
                for (int t = 0; t < r; ++t) {
                    std::memcpy(x_contig.data() + size_t(t) * size_t(ch),
                                x_strided.data() + size_t(t) * size_t(x_stride),
                                size_t(ch) * sizeof(float));
                }
                Buffer dx_s(x_strided), dx_c(x_contig), ds_ref(st0), ds_got(st0);
                Buffer do_ref(size_t(r) * size_t(ch) * 4), do_got(size_t(r) * size_t(ch) * 4);
                p::conv4_silu(dx_c.as(), ds_ref.as(), dw.as(), do_ref.as(), ch, r, stream);
                p::q4_conv4_silu_strided(dx_s.as(), x_stride, ds_got.as(), dw.as(), do_got.as(), ch, r, stream);
                ck(g::stream_synchronize(stream));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "conv4_strided_scalar ch=%d str=%d r=%d out", ch, x_stride, r);
                bad += compare(do_got.read(size_t(r) * size_t(ch)), do_ref.read(size_t(r) * size_t(ch)), lbl, 1e-5f);
                std::snprintf(lbl, sizeof(lbl), "conv4_strided_scalar ch=%d str=%d r=%d state", ch, x_stride, r);
                bad += compare(ds_got.read(st0.size()), ds_ref.read(st0.size()), lbl, 1e-5f);
            }
        }
        // Multi-call state carry across 1, 2, 3, 17, 1024, 1, 2 rows (both contiguous and strided)
        for (int extra_stride : {0, 4096}) {
            const int ch = 256, x_stride = ch + extra_stride;
            const int seq_rows[] = {1, 2, 3, 17, 1024, 1, 2};
            auto w = values(size_t(ch) * 4, 0.3f);
            auto st0 = values(size_t(ch) * 3, 0.15f);
            Buffer dw(w), ds_ref(st0), ds_got(st0);
            int step = 0;
            for (int r : seq_rows) {
                auto x_strided = values(size_t(r) * size_t(x_stride), 0.6f + 0.05f * float(step));
                std::vector<float> x_contig(size_t(r) * size_t(ch));
                for (int t = 0; t < r; ++t) {
                    std::memcpy(x_contig.data() + size_t(t) * size_t(ch),
                                x_strided.data() + size_t(t) * size_t(x_stride),
                                size_t(ch) * sizeof(float));
                }
                Buffer dx_s(x_strided), dx_c(x_contig);
                Buffer do_ref(size_t(r) * size_t(ch) * 4), do_got(size_t(r) * size_t(ch) * 4);
                p::conv4_silu(dx_c.as(), ds_ref.as(), dw.as(), do_ref.as(), ch, r, stream);
                p::q4_conv4_silu_strided(dx_s.as(), x_stride, ds_got.as(), dw.as(), do_got.as(), ch, r, stream);
                ck(g::stream_synchronize(stream));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "conv4_carry str=%d step=%d r=%d out", x_stride, step, r);
                bad += compare(do_got.read(size_t(r) * size_t(ch)), do_ref.read(size_t(r) * size_t(ch)), lbl, 1e-5f);
                std::snprintf(lbl, sizeof(lbl), "conv4_carry str=%d step=%d r=%d state", x_stride, step, r);
                bad += compare(ds_got.read(st0.size()), ds_ref.read(st0.size()), lbl, 1e-5f);
                ++step;
            }
        }
    }

    // ---- Wave2-B: q4_gdn_step_sigmoid_strided vs q4_split_2d + conv4_silu + gdn_step_sigmoid + to_half ----
    {
        struct StridedGdnCase { int rows, dim, heads, keys, extra_z_pad; bool use_ba_raw; bool emit_f16; };
        const StridedGdnCase cases[] = {
            {  1, 128,  8,  4, 0, true,  false},
            {  7, 128,  8,  4, 0, true,  true },
            { 16, 128,  8,  4, 0, true,  true },
            { 40,  64,  4,  2, 0, true,  true },
            { 40, 128,  8,  4, 3, true,  true }, // scalar z_stride % 4 != 0 fallback
            { 64, 128,  8,  4, 0, false, true }, // separate alpha/beta (beta_alpha_raw == nullptr)
            {128, 128, 16,  8, 0, true,  false},
            {256, 128, 16,  8, 0, true,  true },
        };
        for (const auto& tc : cases) {
            const int conv_dim = (2 * tc.keys + tc.heads) * tc.dim;
            const int d_inner = tc.heads * tc.dim;
            const int qg_stride = conv_dim + d_inner + tc.extra_z_pad;
            const int ba_stride = 2 * tc.heads;
            const size_t state_n = size_t(tc.heads) * size_t(tc.dim) * size_t(tc.dim);
            const size_t out_n = size_t(tc.rows) * size_t(d_inner);

            auto qkv_gate = values(size_t(tc.rows) * size_t(qg_stride), 0.7f);
            // beta_alpha stores beta FIRST [0..heads-1], alpha SECOND [heads..2*heads-1]
            auto ba_raw = values(size_t(tc.rows) * size_t(ba_stride), 0.5f);
            for (size_t i = 0; i < ba_raw.size(); ++i) ba_raw[i] += (int(i % ba_stride) < tc.heads) ? 0.3f : -0.4f;
            auto conv_w = values(size_t(conv_dim) * 4, 0.25f);
            auto past0 = values(size_t(conv_dim) * 3, 0.1f);
            auto dt = values(size_t(tc.heads), 0.15f);
            auto decay = values(size_t(tc.heads), 0.1f);
            for (auto& v : decay) v = -0.35f - std::abs(v);
            auto st0 = values(state_n, 0.04f);
            auto onorm = values(size_t(tc.dim), 0.15f);
            for (auto& v : onorm) v += 1.0f;

            // Reference path: q4_split_2d (when extra_z_pad == 0; else host extract) + conv4_silu + gdn_step_sigmoid + to_half
            Buffer d_qg(qkv_gate), d_ba(ba_raw), d_cw(conv_w), d_dt(dt), d_dec(decay), d_on(onorm);
            Buffer d_proj_ref(size_t(tc.rows) * size_t(conv_dim) * 4);
            Buffer d_z_ref(out_n * 4);
            if (tc.extra_z_pad == 0) {
                p::q4_split_2d(d_qg.as(), d_proj_ref.as(), d_z_ref.as(), conv_dim, d_inner, tc.rows, stream);
            } else {
                std::vector<float> h_proj(size_t(tc.rows) * size_t(conv_dim)), h_z(out_n);
                for (int r = 0; r < tc.rows; ++r) {
                    std::memcpy(&h_proj[size_t(r) * conv_dim], &qkv_gate[size_t(r) * qg_stride], size_t(conv_dim) * 4);
                    std::memcpy(&h_z[size_t(r) * d_inner], &qkv_gate[size_t(r) * qg_stride + conv_dim], size_t(d_inner) * 4);
                }
                d_proj_ref.put(h_proj.data(), h_proj.size() * 4);
                d_z_ref.put(h_z.data(), h_z.size() * 4);
            }
            Buffer d_beta_ref(size_t(tc.rows) * size_t(tc.heads) * 4);
            Buffer d_alpha_ref(size_t(tc.rows) * size_t(tc.heads) * 4);
            p::q4_split_2d(d_ba.as(), d_beta_ref.as(), d_alpha_ref.as(), tc.heads, tc.heads, tc.rows, stream);

            Buffer d_past_ref(past0), d_qkv_ref(size_t(tc.rows) * size_t(conv_dim) * 4);
            Buffer d_st_ref(st0), d_out_ref(out_n * 4), d_out_h_ref(out_n * 2), d_out_h_ref_f32(out_n * 4);
            p::conv4_silu(d_proj_ref.as(), d_past_ref.as(), d_cw.as(), d_qkv_ref.as(), conv_dim, tc.rows, stream);
            p::gdn_step_sigmoid(d_qkv_ref.as(), d_alpha_ref.as(), d_beta_ref.as(), d_dt.as(), d_dec.as(),
                                d_st_ref.as(), d_z_ref.as(), d_on.as(), d_out_ref.as(),
                                tc.dim, tc.heads, tc.keys, tc.rows, 1e-5f, stream);
            if (tc.emit_f16) {
                p::to_half(d_out_ref.as(), d_out_h_ref.ptr, d_inner, d_inner, tc.rows, stream);
                p::f16_to_f32(d_out_h_ref.as<uint16_t>(), d_out_h_ref_f32.as(), out_n, stream);
            }

            // Strided fused path: q4_conv4_silu_strided + q4_gdn_step_sigmoid_strided (0 splits, optional direct FP16!)
            Buffer d_past_got(past0), d_qkv_got(size_t(tc.rows) * size_t(conv_dim) * 4);
            Buffer d_beta_got(size_t(tc.rows) * size_t(tc.heads) * 4);
            Buffer d_alpha_got(size_t(tc.rows) * size_t(tc.heads) * 4);
            if (!tc.use_ba_raw) {
                p::q4_split_2d(d_ba.as(), d_beta_got.as(), d_alpha_got.as(), tc.heads, tc.heads, tc.rows, stream);
            }
            Buffer d_st_got(st0), d_out_got(out_n * 4), d_out_h_got(out_n * 2), d_out_h_got_f32(out_n * 4);
            p::q4_conv4_silu_strided(d_qg.as(), qg_stride, d_past_got.as(), d_cw.as(), d_qkv_got.as(),
                                     conv_dim, tc.rows, stream);
            p::q4_gdn_step_sigmoid_strided(d_qkv_got.as(), d_alpha_got.as(), d_beta_got.as(),
                                           tc.use_ba_raw ? d_ba.as() : nullptr, tc.use_ba_raw ? ba_stride : 0,
                                           d_dt.as(), d_dec.as(), d_st_got.as(),
                                           d_qg.as() + conv_dim, qg_stride,
                                           d_on.as(), d_out_got.as(), tc.emit_f16 ? d_out_h_got.ptr : nullptr,
                                           tc.dim, tc.heads, tc.keys, tc.rows, 1e-5f, stream);
            if (tc.emit_f16) {
                p::f16_to_f32(d_out_h_got.as<uint16_t>(), d_out_h_got_f32.as(), out_n, stream);
            }
            ck(g::stream_synchronize(stream));

            char lbl[160];
            std::snprintf(lbl, sizeof(lbl), "gdn_strided r=%d d=%d h=%d pad=%d ba=%d f16=%d state",
                          tc.rows, tc.dim, tc.heads, tc.extra_z_pad, int(tc.use_ba_raw), int(tc.emit_f16));
            bad += compare(d_st_got.read(state_n), d_st_ref.read(state_n), lbl, 1e-5f);
            std::snprintf(lbl, sizeof(lbl), "gdn_strided r=%d d=%d h=%d pad=%d ba=%d f16=%d past",
                          tc.rows, tc.dim, tc.heads, tc.extra_z_pad, int(tc.use_ba_raw), int(tc.emit_f16));
            bad += compare(d_past_got.read(past0.size()), d_past_ref.read(past0.size()), lbl, 1e-5f);
            if (tc.emit_f16) {
                std::snprintf(lbl, sizeof(lbl), "gdn_strided r=%d d=%d h=%d pad=%d ba=%d f16=%d out_f16",
                              tc.rows, tc.dim, tc.heads, tc.extra_z_pad, int(tc.use_ba_raw), int(tc.emit_f16));
                bad += compare(d_out_h_got_f32.read(out_n), d_out_h_ref_f32.read(out_n), lbl, 2e-3f);
            } else {
                std::snprintf(lbl, sizeof(lbl), "gdn_strided r=%d d=%d h=%d pad=%d ba=%d f16=%d out_f32",
                              tc.rows, tc.dim, tc.heads, tc.extra_z_pad, int(tc.use_ba_raw), int(tc.emit_f16));
                bad += compare(d_out_got.read(out_n), d_out_ref.read(out_n), lbl, 1e-5f);
            }
        }
    }
    ck(g::stream_destroy(stream));return bad?1:0;
}
